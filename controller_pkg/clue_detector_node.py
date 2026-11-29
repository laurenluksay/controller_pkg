"""
clue_detector_node.py - finds the clue board in the live camera feed and reads it.

Subscribes:
    /selected_camera_feed  (sensor_msgs/Image)  - the camera chosen by the state machine
    /camera_select         (std_msgs/String)    - which camera that is (front/back/left/right)
Publishes:
    /clue_detector/debug_image (sensor_msgs/Image) - the camera image with the detected
                                                     board outline and corners drawn on it
    /clue_detector/board_image (sensor_msgs/Image) - the detected board's grey middle,
                                                     straightened to a flat 600 x 400 picture
                                                     (only published when a board is found)
    /clue_detector/slots_image (sensor_msgs/Image) - the straightened board with its character
                                                     slots drawn on it: green = letter,
                                                     red = empty slot, and the character the
                                                     CNN read above each letter slot
                                                     (only published when a board is found)
    /clue_detector/read        (std_msgs/String)   - what the CNN read on this frame, as
                                                     '<top line>,<bottom line>',
                                                     e.g. 'MOTIVE,FAME N GLORY'
                                                     (only published when a board is found)

The detection, straightening and character splitting live in clue_detection.py
(detect_board, straighten_board, split_characters, prepare_slot_for_cnn).
The CNN was trained in Colab (ENPH353_Clue_CNN.ipynb) and saved as clue_cnn.keras.
"""

import os

# IMPORTANT: cv2 must be imported BEFORE tensorflow. If tensorflow loads first,
# importing OpenCV afterwards crashes Python ("Aborted" / segmentation fault),
# because both bring their own copies of some shared libraries.
import cv2

# Hide TensorFlow's information messages (only show warnings and errors).
# Must be set before tensorflow is imported.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import rclpy
import tensorflow as tf
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from controller_pkg.clue_detection import (detect_board, straighten_board,
                                           split_characters, prepare_slot_for_cnn,
                                           CNN_SLOT_HEIGHT, CNN_SLOT_WIDTH)


# Smallest board outline area (pixels) worth reading, for each camera.
# Boards smaller than this are too far away to read. Only a minimum, so a board
# that ends up closer after route tuning still passes.
# Smallest real board in the saved photos: ~6400 px (sign 4, front). Tune live.
MIN_BOARD_AREA_BY_CAMERA = {
    'front': 3000,
    'back': 3000,
    'left': 3000,
    'right': 3000,
}

# The camera selector starts on the front camera, so we do too
STARTING_CAMERA = 'front'

# Slot box colours on the slots debug picture (BGR)
LETTER_BOX_COLOUR = (0, 200, 0)     # green = slot has a letter
EMPTY_BOX_COLOUR = (0, 0, 255)      # red = empty slot (space or unused)
READ_TEXT_COLOUR = (0, 0, 255)      # red = character the CNN read

# Where the trained CNN is. Both laptops use the same workspace folder, so this
# default works on both; it can be changed with the 'model_path' ROS parameter.
DEFAULT_MODEL_PATH = os.path.expanduser(
    '~/2026_competition_ws/src/controller_pkg/models/clue_cnn.keras')

# If the CNN is less sure than this about a slot, treat the slot as empty.
# Why: split_characters sometimes marks the empty slot right after the last letter
# as "has a letter" (a little blur from the letter spills into it). The CNN then
# guesses at a nearly blank slot, e.g. 'PIT CREQ' -> 'PIT CREQH' at 38-46 % sure,
# while real letters are read at 99-100 % sure.
MIN_CHARACTER_CONFIDENCE = 0.6

# The CNN's 36 outputs, in the same order as in training:
# letters A-Z are outputs 0-25, digits 0-9 are outputs 26-35
ALL_CHARACTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'


def draw_slot_boxes(board_bgr, line):
    """
    Input:  a straightened board image (drawn on in place) and one line dictionary
            from split_characters ('boxes' and 'has_letter').
    Output: none - draws a green box for each letter slot, red for each empty one.
    """
    for slot_number in range(len(line['boxes'])):
        left, top, right, bottom = line['boxes'][slot_number]
        if line['has_letter'][slot_number]:
            colour = LETTER_BOX_COLOUR
        else:
            colour = EMPTY_BOX_COLOUR
        cv2.rectangle(board_bgr, (left, top), (right - 1, bottom - 1), colour, 1)


def draw_read_characters(board_bgr, line, line_text):
    """
    Input:  a straightened board image (drawn on in place), one line dictionary
            from split_characters, and the text the CNN read for that line
            (one character per slot, ' ' for empty slots).
    Output: none - writes each read character just above its slot box.
    """
    for slot_number in range(len(line['boxes'])):
        character = line_text[slot_number]
        if character == ' ':
            continue
        left, top, right, bottom = line['boxes'][slot_number]
        cv2.putText(board_bgr, character, (left + 12, top - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, READ_TEXT_COLOUR, 2)


class ClueDetectorNode(Node):

    def __init__(self):
        super().__init__('clue_detector_node')

        # Converts between ROS Image messages and OpenCV images
        self.bridge = CvBridge()

        # Which camera the feed is currently coming from
        self.current_camera = STARTING_CAMERA

        # Load the trained CNN once, at startup
        self.declare_parameter('model_path', DEFAULT_MODEL_PATH)
        model_path = self.get_parameter('model_path').value
        self.get_logger().info('Loading CNN from ' + model_path)
        self.cnn_model = tf.keras.models.load_model(model_path)

        # Run the CNN once on a blank slot. The very first run is slow (TensorFlow
        # sets itself up), so doing it now keeps the first real frame fast.
        blank_slots = np.zeros((1, CNN_SLOT_HEIGHT, CNN_SLOT_WIDTH, 3), dtype=np.float32)
        self.cnn_model(blank_slots, training=False)
        self.get_logger().info('CNN loaded and ready')

        # Camera images: sensor-data QoS drops old frames instead of queueing them
        self.image_subscriber = self.create_subscription(
            Image, '/selected_camera_feed', self.image_callback, qos_profile_sensor_data)

        # Camera choice from the state machine
        self.camera_select_subscriber = self.create_subscription(
            String, '/camera_select', self.camera_select_callback, 10)

        # Debug picture, to watch the detection in rqt_image_view
        self.debug_image_publisher = self.create_publisher(
            Image, '/clue_detector/debug_image', 10)

        # Straightened board picture, to check the perspective transform live
        self.board_image_publisher = self.create_publisher(
            Image, '/clue_detector/board_image', 10)

        # Straightened board with the character slots and read characters drawn on it
        self.slots_image_publisher = self.create_publisher(
            Image, '/clue_detector/slots_image', 10)

        # What the CNN read on each frame, as '<top line>,<bottom line>'
        self.read_publisher = self.create_publisher(
            String, '/clue_detector/read', 10)

        self.get_logger().info('Clue detector started, assuming "' +
                               self.current_camera + '" camera')

    def camera_select_callback(self, message):
        """Remember which camera the feed is now coming from."""
        camera_name = message.data
        if camera_name in MIN_BOARD_AREA_BY_CAMERA:
            self.current_camera = camera_name
        else:
            self.get_logger().warn('Unknown camera name: ' + camera_name)

    def read_slots(self, top_line, bottom_line):
        """
        Runs the CNN on every slot that has a letter, in both lines at once.

        Inputs:  the two line dictionaries from split_characters.
        Outputs: (top_text, bottom_text, lowest_confidence, dropped_slots,
                  faintest_kept_blue)
            top_text, bottom_text - one character per slot, ' ' for empty slots
                                    (so position k in the text = slot k)
            lowest_confidence     - the CNN's confidence (0-1) for its least sure
                                    character that was kept (1.0 if none)
            dropped_slots         - one description per slot treated as empty because
                                    the CNN was less sure than MIN_CHARACTER_CONFIDENCE,
                                    e.g. 'bottom slot 8: H 42%, blue 5.1%'
            faintest_kept_blue    - the lowest blue fraction (0-1) of any kept letter
                                    (1.0 if none) - to compare with the dropped slots
        """
        # 1. Collect the prepared images of all letter slots, and remember where
        #    each one came from (which line, which slot)
        prepared_slots = []
        slot_positions = []
        lines = [top_line, bottom_line]
        for line_number in range(2):
            line = lines[line_number]
            for slot_number in range(len(line['images'])):
                if line['has_letter'][slot_number]:
                    prepared_slots.append(prepare_slot_for_cnn(line['images'][slot_number]))
                    slot_positions.append((line_number, slot_number))

        # Start both lines as all spaces, one per slot
        line_characters = [
            [' '] * len(top_line['images']),
            [' '] * len(bottom_line['images']),
        ]
        lowest_confidence = 1.0
        dropped_slots = []
        faintest_kept_blue = 1.0
        line_names = ['top', 'bottom']

        # 2. Run the CNN on all letter slots in one go (much faster than one by one).
        #    The result has one row per slot, each with 36 probabilities.
        if len(prepared_slots) > 0:
            slot_batch = np.array(prepared_slots)
            all_probabilities = self.cnn_model(slot_batch, training=False).numpy()

            # 3. For each slot, pick the most likely character and put it in place
            for result_number in range(len(slot_positions)):
                line_number, slot_number = slot_positions[result_number]
                probabilities = all_probabilities[result_number]

                best_class = int(np.argmax(probabilities))
                confidence = float(probabilities[best_class])

                # How much of this slot is letter-blue (what has_letter was based on)
                blue_fraction = lines[line_number]['blue_fractions'][slot_number]

                # Too unsure: most likely a nearly blank slot, so leave it as a space,
                # and write down the details so we can see what kind of slot it was
                if confidence < MIN_CHARACTER_CONFIDENCE:
                    dropped_slots.append(
                        line_names[line_number] + ' slot ' + str(slot_number) + ': ' +
                        ALL_CHARACTERS[best_class] + ' ' + str(round(confidence * 100)) +
                        '%, blue ' + str(round(blue_fraction * 100, 1)) + '%')
                    continue

                line_characters[line_number][slot_number] = ALL_CHARACTERS[best_class]
                if confidence < lowest_confidence:
                    lowest_confidence = confidence
                if blue_fraction < faintest_kept_blue:
                    faintest_kept_blue = blue_fraction

        # 4. Turn the character lists into text
        top_text = ''.join(line_characters[0])
        bottom_text = ''.join(line_characters[1])
        return (top_text, bottom_text, lowest_confidence, dropped_slots,
                faintest_kept_blue)

    def image_callback(self, image_message):
        """Runs once per camera frame: find the board, publish the debug picture and,
        if a board was found, the straightened board, its character slots and what
        the CNN read."""
        # 1. ROS Image -> OpenCV image (BGR, like cv2.imread gives)
        photo_bgr = self.bridge.imgmsg_to_cv2(image_message, desired_encoding='bgr8')

        # 2. Find the board, using this camera's minimum size
        min_board_area = MIN_BOARD_AREA_BY_CAMERA[self.current_camera]
        ordered_corners, board_contour = detect_board(photo_bgr, min_board_area)

        # 3. Draw what was found on a copy of the image
        debug_image = photo_bgr.copy()
        if board_contour is not None:
            cv2.drawContours(debug_image, [board_contour], -1, (0, 255, 0), 2)
        if ordered_corners is not None:
            corner_labels = ['TL', 'TR', 'BR', 'BL']
            for corner_index in range(4):
                corner_x = int(ordered_corners[corner_index][0])
                corner_y = int(ordered_corners[corner_index][1])
                cv2.circle(debug_image, (corner_x, corner_y), 6, (0, 255, 255), -1)
                cv2.putText(debug_image, corner_labels[corner_index],
                            (corner_x + 8, corner_y + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            # At most one log line per second, so the terminal doesn't flood
            # (Marnu's route tests count these lines, so keep this one)
            self.get_logger().info('Board found on ' + self.current_camera + ' camera',
                                   throttle_duration_sec=1.0)

            # Straighten the board and publish it, keeping the original timestamp
            straight_board = straighten_board(photo_bgr, ordered_corners)
            board_message = self.bridge.cv2_to_imgmsg(straight_board, encoding='bgr8')
            board_message.header = image_message.header
            self.board_image_publisher.publish(board_message)

            # Split the board into character slots, and read them with the CNN
            top_line, bottom_line = split_characters(straight_board)
            (top_text, bottom_text, lowest_confidence, dropped_slots,
             faintest_kept_blue) = self.read_slots(top_line, bottom_line)

            # Publish what was read: spaces at the end of each line are just
            # unused slots, so remove them ('MOTIVE' rather than 'MOTIVE     ')
            read_message = String()
            read_message.data = top_text.rstrip() + ',' + bottom_text.rstrip()
            self.read_publisher.publish(read_message)

            # What was read, at most two log lines per second
            self.get_logger().info(
                'Read on ' + self.current_camera + ' camera: ' + read_message.data +
                '   (least sure character: ' + str(round(lowest_confidence * 100)) + '%)',
                throttle_duration_sec=0.5)

            # Every time an unsure slot is dropped (not throttled, so none are missed
            # while we check the thresholds). Shows each dropped slot's guess,
            # confidence and blue fraction, plus the faintest letter that was kept.
            if len(dropped_slots) > 0:
                self.get_logger().info(
                    'Dropped ' + str(len(dropped_slots)) + ' unsure slot(s) on ' +
                    self.current_camera + ' camera, read kept: ' + read_message.data +
                    '   [' + ' | '.join(dropped_slots) + ']' +
                    '   faintest kept letter: blue ' +
                    str(round(faintest_kept_blue * 100, 1)) + '%')

            # Picture of the slots, with what the CNN read written above each slot
            slots_image = straight_board.copy()
            draw_slot_boxes(slots_image, top_line)
            draw_slot_boxes(slots_image, bottom_line)
            draw_read_characters(slots_image, top_line, top_text)
            draw_read_characters(slots_image, bottom_line, bottom_text)
            slots_message = self.bridge.cv2_to_imgmsg(slots_image, encoding='bgr8')
            slots_message.header = image_message.header
            self.slots_image_publisher.publish(slots_message)

        cv2.putText(debug_image, 'camera: ' + self.current_camera, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # 4. OpenCV image -> ROS Image, keeping the original timestamp, and publish
        #    (published on every frame - the state machine uses the first one as
        #    its "detector is ready" signal)
        debug_message = self.bridge.cv2_to_imgmsg(debug_image, encoding='bgr8')
        debug_message.header = image_message.header
        self.debug_image_publisher.publish(debug_message)


def main(args=None):
    rclpy.init(args=args)
    node = ClueDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
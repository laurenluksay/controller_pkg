#!/usr/bin/env python3
"""
Training data generator, step 1: make fake clue boards.

Makes random clue boards the same way Miti's clueboard_generator.py does
(same template, font, size, colour and text positions), then roughens them
so they look like the straightened boards our clue detector produces from
the robot's cameras (small, blurry, noisy, slightly off-angle, different
lighting).

This is a testing/training tool only, not part of the robot.

Run it from the controller_pkg folder:
    cd ~/2026_competition_ws/src/controller_pkg
    python3 tools/generate_training_data.py

It saves preview pictures to ~/clue_training/preview/
(clean board on the left, camera-like board on the right).
"""

import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Settings copied from Miti's clueboard_generator.py
# ---------------------------------------------------------------------------

# Blank banner that Miti draws the text onto (600 x 400, same as our board)
BANNER_TEMPLATE_PATH = os.path.expanduser(
    '~/2026_competition_ws/src/2026_competition/src/world_pkg/world/'
    'clueboard_scripts/clue_banner.png')

# Monospace font: every character takes the same width (about 50.5 px)
FONT_PATH = '/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf'
FONT_SIZE = 90

# PIL thinks this is red, but the template was opened with OpenCV (BGR order),
# so in the saved OpenCV image the letters come out pure blue
TEXT_COLOUR = (255, 0, 0)

# Top-left corner of each line of text, in pixels (x, y)
TYPE_TEXT_POSITION = (250, 30)    # top line: clue type, e.g. "VICTIM"
VALUE_TEXT_POSITION = (30, 250)   # bottom line: clue value, e.g. "FAME N GLORY"


# ---------------------------------------------------------------------------
# What the random clues look like
# ---------------------------------------------------------------------------

# The 8 clue types that can appear on the top line
CLUE_TYPES = ['SIZE', 'VICTIM', 'CRIME', 'TIME',
              'PLACE', 'MOTIVE', 'WEAPON', 'BANDIT']

# Characters allowed in a clue value (spaces are added separately)
VALUE_CHARACTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

# Clue values are at most 11 characters this term (Miti, 2026-11-28)
MAX_VALUE_LENGTH = 11

# Chance that any one position inside the value becomes a space
SPACE_CHANCE = 0.15


# ---------------------------------------------------------------------------
# How much to roughen each board (to look like the camera)
# ---------------------------------------------------------------------------

# Our corner detection can be a few pixels off: move each corner up to this far
CORNER_SHIFT_PIXELS = 8

# How wide the board's grey middle can be in the camera photo, in pixels.
# Signs 2 and 4 are about 80 px wide; the closest signs are about 300 px.
# Going a bit below 80 makes the worst boards slightly blurrier than sign 4,
# so the CNN is ready for the worst signs.
SMALLEST_BOARD_WIDTH = 65
LARGEST_BOARD_WIDTH = 320

# Lighting: the whole board gets darker or brighter by this factor
SMALLEST_BRIGHTNESS = 0.5
LARGEST_BRIGHTNESS = 1.2

# Colour tint: each colour channel separately changes by up to +/- 5 %
# (sign 7's letters look bright blue, the others navy)
COLOUR_TINT = 0.05

# Camera noise (standard deviation, in pixel values 0-255)
SMALLEST_NOISE = 2.0
LARGEST_NOISE = 6.0

# Extra blur (out of focus, robot moving, haze across the lake for sign 6).
# Chance that a board gets extra blur at all:
BLUR_CHANCE = 0.5
# How strong that blur is, picked at random between these two values
# (the Gaussian blur's sigma, measured in pixels of the small board)
SMALLEST_BLUR = 0.2
LARGEST_BLUR = 0.6


# ---------------------------------------------------------------------------
# Preview settings
# ---------------------------------------------------------------------------

PREVIEW_FOLDER = os.path.expanduser('~/clue_training/preview')
NUMBER_OF_PREVIEW_BOARDS = 12


def make_random_clue():
    """
    Pick a random clue.

    Inputs:  none
    Outputs: clue_type  - one of the 8 clue type words, e.g. 'MOTIVE'
             clue_value - random string of 1-11 characters (A-Z, 0-9, spaces),
                          e.g. 'K7Q PZ3'
    """
    # Top line: one of the 8 real clue types
    clue_type = random.choice(CLUE_TYPES)

    # Bottom line: pick how long the value is
    value_length = random.randint(1, MAX_VALUE_LENGTH)

    # Build the value one character at a time
    clue_value = ''
    for position in range(value_length):

        # A space is only allowed in the middle (not first or last),
        # and never two spaces in a row
        is_middle_position = 0 < position < value_length - 1
        previous_was_space = clue_value.endswith(' ')

        if is_middle_position and not previous_was_space and random.random() < SPACE_CHANCE:
            clue_value += ' '
        else:
            clue_value += random.choice(VALUE_CHARACTERS)

    return clue_type, clue_value


def draw_clean_board(template_bgr, font, clue_type, clue_value):
    """
    Draw a perfect board, exactly like Miti's generator.

    Inputs:  template_bgr - blank banner (600 x 400 BGR image from cv2.imread)
             font         - the loaded UbuntuMono font (ImageFont)
             clue_type    - text for the top line
             clue_value   - text for the bottom line
    Outputs: 600 x 400 BGR image (numpy array) with the text drawn on
    """
    # Turn a copy of the template into a PIL image, so we can draw text on it
    # (copy, so the template itself never gets drawn on)
    board_pil = Image.fromarray(template_bgr.copy())

    # Get a drawing tool for this image
    drawing_tool = ImageDraw.Draw(board_pil)

    # Write the clue type on the top line and the value on the bottom line
    drawing_tool.text(TYPE_TEXT_POSITION, clue_type, fill=TEXT_COLOUR, font=font)
    drawing_tool.text(VALUE_TEXT_POSITION, clue_value, fill=TEXT_COLOUR, font=font)

    # Turn it back into a numpy array (OpenCV image)
    clean_board = np.array(board_pil)

    return clean_board


def make_board_look_like_camera(clean_board):
    """
    Roughen a perfect board so it looks like one our robot straightened
    from a camera photo.

    Inputs:  clean_board - 600 x 400 BGR image from draw_clean_board
    Outputs: 600 x 400 BGR image that looks like a straightened camera board
    """
    board_height = clean_board.shape[0]   # 400
    board_width = clean_board.shape[1]    # 600

    # --- 1. Corner errors: warp the board slightly, as if our detected
    #        corners were a few pixels off ---
    # The board's real corners, in the order TL, TR, BR, BL
    real_corners = np.float32([
        [0, 0],
        [board_width - 1, 0],
        [board_width - 1, board_height - 1],
        [0, board_height - 1],
    ])

    # Move each corner by a small random amount
    shifted_corners = real_corners.copy()
    for corner_index in range(4):
        shifted_corners[corner_index][0] += random.uniform(-CORNER_SHIFT_PIXELS, CORNER_SHIFT_PIXELS)
        shifted_corners[corner_index][1] += random.uniform(-CORNER_SHIFT_PIXELS, CORNER_SHIFT_PIXELS)

    # Same functions as straighten_board: get the 3 x 3 warp, then apply it.
    # BORDER_REPLICATE fills any gaps at the edges with the nearby grey.
    warp_matrix = cv2.getPerspectiveTransform(real_corners, shifted_corners)
    board = cv2.warpPerspective(clean_board, warp_matrix, (board_width, board_height),
                                borderMode=cv2.BORDER_REPLICATE)

    # --- 2. Low resolution: shrink the board to the size it would be
    #        in the camera photo ---
    small_width = random.randint(SMALLEST_BOARD_WIDTH, LARGEST_BOARD_WIDTH)
    small_height = round(small_width * board_height / board_width)   # keep the 3 : 2 shape
    small_board = cv2.resize(board, (small_width, small_height), interpolation=cv2.INTER_AREA)

    # Switch to decimals so the next steps can multiply and add freely
    small_board = small_board.astype(np.float32)

    # --- 3. Lighting: overall brightness, plus a slight tint per colour ---
    brightness = random.uniform(SMALLEST_BRIGHTNESS, LARGEST_BRIGHTNESS)
    for channel in range(3):
        channel_tint = random.uniform(1 - COLOUR_TINT, 1 + COLOUR_TINT)
        small_board[:, :, channel] = small_board[:, :, channel] * brightness * channel_tint

    # --- 4. Camera noise: add a small random amount to every pixel ---
    noise_strength = random.uniform(SMALLEST_NOISE, LARGEST_NOISE)
    noise = np.random.normal(0, noise_strength, small_board.shape)
    small_board = small_board + noise

    # Keep every pixel value between 0 and 255, and go back to whole numbers
    small_board = np.clip(small_board, 0, 255).astype(np.uint8)

    # --- 5. Sometimes extra blur, of a random strength ---
    if random.random() < BLUR_CHANCE:
        blur_strength = random.uniform(SMALLEST_BLUR, LARGEST_BLUR)
        # (0, 0) tells OpenCV to pick the blur window size from the strength
        small_board = cv2.GaussianBlur(small_board, (0, 0), blur_strength)

    # --- 6. Stretch back to 600 x 400, like straighten_board does
    #        (warpPerspective uses the same linear stretching) ---
    camera_like_board = cv2.resize(small_board, (board_width, board_height),
                                   interpolation=cv2.INTER_LINEAR)

    return camera_like_board


def main():
    # Open the blank banner template
    template_bgr = cv2.imread(BANNER_TEMPLATE_PATH)
    if template_bgr is None:
        print('Could not open the banner template at:')
        print('  ' + BANNER_TEMPLATE_PATH)
        print('Check the path and change BANNER_TEMPLATE_PATH at the top of this file.')
        sys.exit(1)
    print('Template size (height, width, channels):', template_bgr.shape)

    # Load the font
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

    # Make the preview folder (no error if it already exists)
    os.makedirs(PREVIEW_FOLDER, exist_ok=True)

    # Make the preview boards, one at a time
    for board_number in range(NUMBER_OF_PREVIEW_BOARDS):

        # Pick random text and draw the perfect board
        clue_type, clue_value = make_random_clue()
        clean_board = draw_clean_board(template_bgr, font, clue_type, clue_value)

        # Roughen it so it looks like the camera
        camera_like_board = make_board_look_like_camera(clean_board)

        # Put the clean and roughened boards side by side, and save
        side_by_side = np.hstack([clean_board, camera_like_board])
        filename = 'board_{:02d}.png'.format(board_number)
        cv2.imwrite(os.path.join(PREVIEW_FOLDER, filename), side_by_side)

        # Quotes around the value so spaces are easy to see
        print(filename, '  type:', clue_type, '  value: "' + clue_value + '"')

    print('Saved', NUMBER_OF_PREVIEW_BOARDS, 'previews to', PREVIEW_FOLDER)


if __name__ == '__main__':
    main()
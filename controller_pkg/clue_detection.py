"""
clue_detection.py - finds the clue board in a camera image, straightens it,
and cuts it into one small image per character.

This is NOT a ROS node. It's a plain Python module with the detection functions
(tested on saved photos with tools/contour_test.py, tools/straighten_test.py and
tools/split_test.py), so the clue detector node can import them and stay short.

Usage from a node in this package:
    from controller_pkg.clue_detection import (detect_board, straighten_board,
                                               split_characters)

Main functions:
    detect_board(photo_bgr, min_board_area) -> 4 ordered corners of the board's
    grey middle [top-left, top-right, bottom-right, bottom-left], or None.

    straighten_board(photo_bgr, ordered_corners) -> a flat, straight-on picture
    of the grey middle, always BOARD_IMAGE_WIDTH x BOARD_IMAGE_HEIGHT pixels.

    split_characters(board_bgr) -> the top line (clue type) and bottom line
    (clue value) of a straightened board, each cut into fixed-width character
    slots, with a True/False "has a letter" flag for every slot.
"""

import cv2
import numpy as np


# Blue border colour range (OpenCV HSV: hue 0-179, sat 0-255, val 0-255).
# Tuned with tools/hsv_test.py on 7 sign photos (2026-11-27):
#   border saturation >= 126, water saturation <= 60, so sat min = 90.
BLUE_LOWER = np.array([110, 90, 40])
BLUE_UPPER = np.array([130, 255, 255])

# A real board is a blue frame around a grey middle, so only part of it is blue.
# Measured: real boards 0.41-0.47, solid blue blocks/slabs (backs of signs) ~1.0.
MAX_BLUE_FRACTION = 0.7

# How much approxPolyDP may simplify an outline, as a fraction of its perimeter.
# 0.02 gave exactly 4 corners on all 7 photos.
CORNER_SIMPLIFY_FRACTION = 0.02

# A board whose outline comes within this many pixels of the image border is
# probably cut off (only partly in view), so its corners would be wrong. Skip it.
EDGE_MARGIN = 5

# Size of the straightened board picture, in pixels.
# The grey middle (clue banner) is 0.15 m x 0.10 m in Miti's clue board model,
# so the picture keeps the same 3 : 2 shape (600 / 400 = 0.15 / 0.10).
# Miti's banner images are also 600 x 400, so text positions match 1 : 1.
BOARD_IMAGE_WIDTH = 600
BOARD_IMAGE_HEIGHT = 400

# ---------------------------------------------------------------------------
# Character splitting constants.
# Text layout from Miti's clueboard_generator.py: monospace font (UbuntuMono),
# top line drawn at x = 250, bottom line at x = 30. Measured on a clean
# generated banner and on our 7 straightened boards (2026-11-28).
# ---------------------------------------------------------------------------

# Colour range of the blue letters on the straightened board. Wider than the
# border range above, because letters on small/far boards are blurred into the
# grey background and look paler. The grey background has saturation ~0.
LETTER_BLUE_LOWER = np.array([100, 50, 30])
LETTER_BLUE_UPPER = np.array([140, 255, 255])

# Width of one character slot in pixels (measured ~50.5 px; kept as a decimal so
# the slots don't drift - rounding to 50 would be ~5 px off by the 11th slot).
CHARACTER_SLOT_WIDTH = 50.5

# Where each line's first slot starts (x), before the per-image adjustment.
TOP_LINE_START_X = 250
BOTTOM_LINE_START_X = 30

# Number of slots per line. Top: longest clue type is 6 letters (VICTIM, MOTIVE,
# WEAPON, BANDIT). Bottom: clue values are at most 11 characters this term
# (confirmed by Miti 2026-11-28).
TOP_LINE_SLOT_COUNT = 6
BOTTOM_LINE_SLOT_COUNT = 11

# Rows (y) to cut out for each line: (first row, row after the last).
# Letters measured at y ~42-116 (top) and ~268-340 (bottom, Q tail to ~353),
# with some margin added.
TOP_LINE_Y_RANGE = (30, 130)
BOTTOM_LINE_Y_RANGE = (255, 360)

# Per-image grid adjustment: try moving the whole grid up to this many pixels
# left or right, and keep the position whose slot edges cross the least blue.
MAX_GRID_SHIFT = 10

# When scoring a grid position, count blue pixels within this many columns
# on each side of every slot edge.
SLOT_EDGE_HALF_WIDTH = 2

# A slot counts as "has a letter" if at least this fraction of its pixels are
# blue. Measured: letters 0.13-0.47 (saved boards), 0.22+ live; empty slot next
# to a letter (blur/Q-tail spill) 0.03-0.08 live (2026-11-29). 0.12 sits between.
MIN_LETTER_FRACTION = 0.12

# Size every slot image is resized to before it goes into the CNN.
# Slots come out 50 or 51 px wide (rounded edges) and 100 px (top line) or
# 105 px (bottom line) tall, but the CNN needs every input to be the same size.
CNN_SLOT_WIDTH = 50
CNN_SLOT_HEIGHT = 105


def find_blue_contours(photo_bgr):
    """
    Input:  a colour photo (BGR).
    Output: (list of outer contours of the blue blobs, the blue mask).
    """
    photo_hsv = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(photo_hsv, BLUE_LOWER, BLUE_UPPER)

    # RETR_EXTERNAL: only outermost outlines (skips the letters inside the board)
    contours, hierarchy = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
    return contours, blue_mask


def measure_blue_fraction(contour, blue_mask):
    """
    Input:  one contour, and the blue mask it was found in.
    Output: fraction of the area inside the outline that is blue
            (~0.4 for a real board, ~1.0 for a solid blue block).
    """
    inside_outline = np.zeros_like(blue_mask)
    cv2.drawContours(inside_outline, [contour], -1, 255, cv2.FILLED)

    blue_inside_outline = cv2.bitwise_and(blue_mask, inside_outline)

    blue_pixel_count = cv2.countNonZero(blue_inside_outline)
    outline_area = cv2.contourArea(contour)
    if outline_area == 0:
        return 1.0                      # degenerate outline: treat as not a board
    return blue_pixel_count / outline_area


def touches_image_edge(contour, image_width, image_height):
    """
    Input:  one contour, and the image's width and height in pixels.
    Output: True if the contour comes within EDGE_MARGIN pixels of any image edge
            (so the board is probably cut off), otherwise False.
    """
    x, y, width, height = cv2.boundingRect(contour)

    touches_left = x <= EDGE_MARGIN
    touches_top = y <= EDGE_MARGIN
    touches_right = x + width >= image_width - EDGE_MARGIN
    touches_bottom = y + height >= image_height - EDGE_MARGIN

    return touches_left or touches_top or touches_right or touches_bottom


def find_grey_middle_corners(board_contour, blue_mask):
    """
    Finds the 4 corners of the board's grey middle (inside the blue frame).
    Uses the grey middle, not the outer outline, because the outer outline also
    includes the board's dark blue side edge when seen at an angle.

    Input:  the board's outer contour, and the blue mask.
    Output: 4 x 2 array of (x, y) corners (any order), or None if not 4 corners.
    """
    whole_board = np.zeros_like(blue_mask)
    cv2.drawContours(whole_board, [board_contour], -1, 255, cv2.FILLED)

    not_blue = cv2.bitwise_not(blue_mask)
    grey_middle = cv2.bitwise_and(whole_board, not_blue)

    middle_contours, hierarchy = cv2.findContours(grey_middle, cv2.RETR_EXTERNAL,
                                                  cv2.CHAIN_APPROX_SIMPLE)
    if len(middle_contours) == 0:
        return None
    middle_contour = max(middle_contours, key=cv2.contourArea)

    perimeter = cv2.arcLength(middle_contour, True)
    simplified = cv2.approxPolyDP(middle_contour,
                                  CORNER_SIMPLIFY_FRACTION * perimeter, True)

    if len(simplified) != 4:
        return None
    return simplified.reshape(4, 2)


def order_corners(corners):
    """
    Input:  4 x 2 array of (x, y) points in any order.
    Output: 4 x 2 array in the order [top-left, top-right, bottom-right, bottom-left].
    (Image y grows downward: x+y smallest at top-left, y-x smallest at top-right.)
    """
    corner_sums = corners[:, 0] + corners[:, 1]
    corner_differences = corners[:, 1] - corners[:, 0]

    top_left = corners[np.argmin(corner_sums)]
    bottom_right = corners[np.argmax(corner_sums)]
    top_right = corners[np.argmin(corner_differences)]
    bottom_left = corners[np.argmax(corner_differences)]

    return np.array([top_left, top_right, bottom_right, bottom_left])


def straighten_board(photo_bgr, ordered_corners):
    """
    Turns the angled board in the photo into a flat, straight-on picture of its
    grey middle (inverse perspective transform), always the same size.

    Inputs:
        photo_bgr       - the camera image (BGR)
        ordered_corners - 4 x 2 array [TL, TR, BR, BL] of the grey middle's
                          corners in image pixels, as detect_board returns them
    Output: BGR image, BOARD_IMAGE_HEIGHT rows x BOARD_IMAGE_WIDTH columns.
    """
    # 1. Where the corners are now (in the photo). OpenCV needs float32 here.
    source_corners = ordered_corners.astype(np.float32)

    # 2. Where the corners should end up: the corners of the output picture,
    #    in the same order TL, TR, BR, BL. Last pixel index = size - 1.
    right_edge = BOARD_IMAGE_WIDTH - 1
    bottom_edge = BOARD_IMAGE_HEIGHT - 1
    destination_corners = np.array([
        [0, 0],                         # top-left
        [right_edge, 0],                # top-right
        [right_edge, bottom_edge],      # bottom-right
        [0, bottom_edge],               # bottom-left
    ], dtype=np.float32)

    # 3. Work out the 3 x 3 matrix that moves the source corners onto the
    #    destination corners (4 point pairs = exactly enough to solve it).
    transform_matrix = cv2.getPerspectiveTransform(source_corners,
                                                   destination_corners)

    # 4. Apply it to the whole photo. Only the area inside the 4 corners lands
    #    inside the output picture, so this also crops to the grey middle.
    #    Output size is given as (width, height).
    straight_board = cv2.warpPerspective(photo_bgr, transform_matrix,
                                         (BOARD_IMAGE_WIDTH, BOARD_IMAGE_HEIGHT))
    return straight_board


def detect_board(photo_bgr, min_board_area):
    """
    Finds the clue board in one camera image.

    Inputs:
        photo_bgr       - the camera image (BGR, as cv_bridge gives it)
        min_board_area  - smallest outline area (pixels) worth reading;
                          smaller boards are too far away to read

    Output: (ordered_corners, board_contour)
        ordered_corners - 4 x 2 array [TL, TR, BR, BL] of the grey middle, or None
        board_contour   - the board's outer outline (for drawing), or None
    If several blobs pass the checks, the biggest one is used (the closest sign).
    """
    contours, blue_mask = find_blue_contours(photo_bgr)
    image_height = photo_bgr.shape[0]      # shape is (rows, columns, colour channels)
    image_width = photo_bgr.shape[1]

    # 1. Collect every blob that passes the size, edge and grey-middle checks
    board_candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_board_area:
            continue
        if touches_image_edge(contour, image_width, image_height):
            continue
        blue_fraction = measure_blue_fraction(contour, blue_mask)
        if blue_fraction > MAX_BLUE_FRACTION:
            continue
        board_candidates.append(contour)

    if len(board_candidates) == 0:
        return None, None

    # 2. Keep the biggest one
    board_contour = max(board_candidates, key=cv2.contourArea)

    # 3. Find and order its 4 corners
    corners = find_grey_middle_corners(board_contour, blue_mask)
    if corners is None:
        return None, board_contour
    ordered_corners = order_corners(corners)
    return ordered_corners, board_contour


# ---------------------------------------------------------------------------
# Character splitting
# ---------------------------------------------------------------------------

def find_letter_mask(board_bgr):
    """
    Input:  a straightened board (BGR, 600 x 400).
    Output: black-and-white mask, same size: 255 where a pixel is letter-blue,
            0 elsewhere (grey background, black drawing, red logo).
    """
    board_hsv = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2HSV)
    letter_mask = cv2.inRange(board_hsv, LETTER_BLUE_LOWER, LETTER_BLUE_UPPER)
    return letter_mask


def get_slot_edges(start_x, slot_count):
    """
    Input:  x where the first slot starts (pixels), and how many slots.
    Output: list of slot_count + 1 whole-number x positions: the left edge of
            every slot, then the right edge of the last one.
            Slot k runs from edges[k] to edges[k + 1].
    """
    slot_edges = []
    for slot_number in range(slot_count + 1):
        edge_x = start_x + CHARACTER_SLOT_WIDTH * slot_number
        slot_edges.append(int(round(edge_x)))
    return slot_edges


def find_best_start_x(line_mask, usual_start_x, slot_count):
    """
    Fine-tunes where the grid starts for this one image, so the slot edges fall
    in the gaps between letters (small corner errors can shift the text a few px).

    Inputs:
        line_mask     - letter mask of one text line only (a horizontal strip)
        usual_start_x - where this line's first slot normally starts
        slot_count    - how many slots the line has
    Output: the best start x (whole number of pixels).
    """
    line_width = line_mask.shape[1]

    # How many blue pixels are in each column of the strip (one number per x)
    blue_count_per_column = np.count_nonzero(line_mask, axis=0)

    best_start_x = usual_start_x
    lowest_blue_on_edges = None

    # Try every grid position from MAX_GRID_SHIFT px left to MAX_GRID_SHIFT px right
    for shift in range(-MAX_GRID_SHIFT, MAX_GRID_SHIFT + 1):
        start_x = usual_start_x + shift
        slot_edges = get_slot_edges(start_x, slot_count)

        # Score: total blue pixels in a thin band around every slot edge.
        # Low score = the edges cut through gaps, not through letters.
        blue_on_edges = 0
        for edge_x in slot_edges:
            band_left = max(edge_x - SLOT_EDGE_HALF_WIDTH, 0)
            band_right = min(edge_x + SLOT_EDGE_HALF_WIDTH + 1, line_width)
            if band_left < band_right:
                blue_on_edges += blue_count_per_column[band_left:band_right].sum()

        # Keep the lowest score. On a tie, keep the smaller shift (closer to usual).
        is_first_try = lowest_blue_on_edges is None
        if is_first_try or blue_on_edges < lowest_blue_on_edges:
            best_start_x = start_x
            lowest_blue_on_edges = blue_on_edges
        elif blue_on_edges == lowest_blue_on_edges:
            if abs(shift) < abs(best_start_x - usual_start_x):
                best_start_x = start_x

    return best_start_x


def cut_line_into_slots(board_bgr, letter_mask, line_y_range, usual_start_x,
                        slot_count):
    """
    Cuts one text line of the board into fixed-width character slots.

    Inputs:
        board_bgr     - straightened board (BGR)
        letter_mask   - find_letter_mask(board_bgr)
        line_y_range  - (first row, row after the last) of this line
        usual_start_x - where this line's first slot normally starts
        slot_count    - how many slots to cut
    Output: a dictionary with
        'images'     - list of slot_count BGR images (one per slot, left to right)
        'has_letter' - list of slot_count True/False (False = space or unused)
        'boxes'      - list of (left, top, right, bottom) pixel boxes, for drawing
        'start_x'    - where the grid ended up starting
        'blue_fractions' - list of slot_count numbers: fraction of each slot's
                       pixels that are letter-blue (compared with
                       MIN_LETTER_FRACTION to decide 'has_letter')
    """
    line_top, line_bottom = line_y_range
    line_mask = letter_mask[line_top:line_bottom, :]

    # 1. Fine-tune where the grid starts for this image
    start_x = find_best_start_x(line_mask, usual_start_x, slot_count)
    slot_edges = get_slot_edges(start_x, slot_count)

    slot_images = []
    slot_has_letter = []
    slot_boxes = []
    slot_blue_fractions = []

    # 2. Cut out each slot and check whether it contains a letter
    for slot_number in range(slot_count):
        slot_left = max(slot_edges[slot_number], 0)
        slot_right = min(slot_edges[slot_number + 1], board_bgr.shape[1])

        slot_image = board_bgr[line_top:line_bottom, slot_left:slot_right]
        slot_mask = line_mask[:, slot_left:slot_right]

        if slot_mask.size > 0:
            blue_fraction = np.count_nonzero(slot_mask) / slot_mask.size
        else:
            blue_fraction = 0.0
        has_letter = blue_fraction >= MIN_LETTER_FRACTION

        slot_images.append(slot_image)
        slot_has_letter.append(has_letter)
        slot_blue_fractions.append(blue_fraction)
        slot_boxes.append((slot_left, line_top, slot_right, line_bottom))

    return {
        'images': slot_images,
        'has_letter': slot_has_letter,
        'boxes': slot_boxes,
        'start_x': start_x,
        'blue_fractions': slot_blue_fractions,
    }


def split_characters(board_bgr):
    """
    Cuts a straightened board into one image per character slot.

    Input:  straightened board from straighten_board (BGR, 600 x 400).
    Output: (top_line, bottom_line)
        top_line    - clue type (SIZE, VICTIM, ...), TOP_LINE_SLOT_COUNT slots
        bottom_line - clue value, BOTTOM_LINE_SLOT_COUNT slots
        Each is a dictionary as returned by cut_line_into_slots:
        'images', 'has_letter', 'boxes', 'start_x', 'blue_fractions'.
    """
    letter_mask = find_letter_mask(board_bgr)

    top_line = cut_line_into_slots(board_bgr, letter_mask, TOP_LINE_Y_RANGE,
                                   TOP_LINE_START_X, TOP_LINE_SLOT_COUNT)
    bottom_line = cut_line_into_slots(board_bgr, letter_mask, BOTTOM_LINE_Y_RANGE,
                                      BOTTOM_LINE_START_X, BOTTOM_LINE_SLOT_COUNT)
    return top_line, bottom_line


def prepare_slot_for_cnn(slot_bgr):
    """
    Gets one slot image ready for the CNN. Used both when making the training
    data and on the robot, so the CNN always sees images prepared the same way.

    Input:  one slot image from split_characters (BGR, about 50 x 100-105 px).
    Output: float32 array, CNN_SLOT_HEIGHT x CNN_SLOT_WIDTH x 3, values 0-1.
            Colours stay in BGR order (OpenCV's order) - training and the
            robot both use BGR, so they match.
    """
    # 1. Resize to the one size the CNN expects. cv2.resize takes (width, height).
    resized_slot = cv2.resize(slot_bgr, (CNN_SLOT_WIDTH, CNN_SLOT_HEIGHT),
                              interpolation=cv2.INTER_AREA)

    # 2. Turn pixel values from whole numbers 0-255 into decimals 0-1
    #    (same scaling as in the Lab 6 license plate reader)
    prepared_slot = resized_slot.astype(np.float32) / 255.0

    return prepared_slot
"""
split_test.py - checks split_characters on the saved sign photos.

Not part of the robot. For every saved photo in ~/sign_frames it:
  1. finds the board (detect_board) and straightens it (straighten_board),
  2. cuts it into character slots (split_characters),
  3. draws the slot boxes on the board: green = letter, red = empty slot,
  4. shows the result in a window and saves it, plus every slot as its own
     small picture, in ~/sign_frames/split/.

Run from the controller_pkg repo folder:
    python3 tools/split_test.py
In the window: press any key for the next photo.
"""

import glob
import os
import sys

import cv2

# Let Python find controller_pkg/clue_detection.py when this script is run
# from the repo folder (this file is in tools/, the package is one folder up).
REPO_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_FOLDER)

from controller_pkg.clue_detection import (detect_board, straighten_board,
                                           split_characters)

PHOTO_FOLDER = os.path.expanduser('~/sign_frames')
OUTPUT_FOLDER = os.path.join(PHOTO_FOLDER, 'split')

# Same minimum board area the live node uses for every camera.
MIN_BOARD_AREA = 3000

LETTER_BOX_COLOUR = (0, 200, 0)     # green (BGR)
EMPTY_BOX_COLOUR = (0, 0, 255)      # red (BGR)


def draw_slot_boxes(board_bgr, line):
    """
    Input:  a board image (drawn on in place) and one line dictionary from
            split_characters ('boxes' and 'has_letter').
    Output: none - draws a green box for each letter slot, red for each empty one.
    """
    for slot_number in range(len(line['boxes'])):
        left, top, right, bottom = line['boxes'][slot_number]
        if line['has_letter'][slot_number]:
            colour = LETTER_BOX_COLOUR
        else:
            colour = EMPTY_BOX_COLOUR
        cv2.rectangle(board_bgr, (left, top), (right - 1, bottom - 1), colour, 1)


def slot_pattern(line):
    """
    Input:  one line dictionary from split_characters.
    Output: text like 'XXX_XXXX___' (X = letter, _ = empty), for printing.
    """
    pattern = ''
    for has_letter in line['has_letter']:
        if has_letter:
            pattern += 'X'
        else:
            pattern += '_'
    return pattern


def save_slot_images(line, line_name, folder):
    """
    Input:  one line dictionary, its name ('top' or 'bottom'), and a folder.
    Output: none - saves every slot as e.g. bottom_03.png (empty ones as
            bottom_03_empty.png, so they're easy to tell apart).
    """
    for slot_number in range(len(line['images'])):
        if line['has_letter'][slot_number]:
            file_name = f'{line_name}_{slot_number:02d}.png'
        else:
            file_name = f'{line_name}_{slot_number:02d}_empty.png'
        cv2.imwrite(os.path.join(folder, file_name), line['images'][slot_number])


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    photo_paths = sorted(glob.glob(os.path.join(PHOTO_FOLDER, '*.png')))
    if len(photo_paths) == 0:
        print(f'No .png photos found in {PHOTO_FOLDER}')
        return

    for photo_path in photo_paths:
        photo_name = os.path.splitext(os.path.basename(photo_path))[0]
        photo_bgr = cv2.imread(photo_path)

        # 1. Find and straighten the board, the same way the live node does
        ordered_corners, board_contour = detect_board(photo_bgr, MIN_BOARD_AREA)
        if ordered_corners is None:
            print(f'{photo_name}: no board found, skipped')
            continue
        board_bgr = straighten_board(photo_bgr, ordered_corners)

        # 2. Cut it into character slots
        top_line, bottom_line = split_characters(board_bgr)

        # 3. Print a summary: where each grid started, and which slots have letters
        print(f'{photo_name}:')
        print(f'    top    start x {top_line["start_x"]:3d}   {slot_pattern(top_line)}')
        print(f'    bottom start x {bottom_line["start_x"]:3d}   {slot_pattern(bottom_line)}')

        # 4. Save every slot as its own picture, in a folder per photo
        slot_folder = os.path.join(OUTPUT_FOLDER, photo_name)
        os.makedirs(slot_folder, exist_ok=True)
        save_slot_images(top_line, 'top', slot_folder)
        save_slot_images(bottom_line, 'bottom', slot_folder)

        # 5. Draw the boxes on a copy of the board, save it and show it
        boxed_board = board_bgr.copy()
        draw_slot_boxes(boxed_board, top_line)
        draw_slot_boxes(boxed_board, bottom_line)
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f'{photo_name}_slots.png'), boxed_board)

        cv2.imshow('split test (any key = next photo)', boxed_board)
        cv2.waitKey(0)

    cv2.destroyAllWindows()
    print(f'Saved results in {OUTPUT_FOLDER}')


if __name__ == '__main__':
    main()
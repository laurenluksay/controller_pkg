"""
score_publisher_node.py - votes on each clue and sends it to the score tracker.

The clue detector reads every camera frame that shows a board, so each sign is
read many times (sometimes with a mistake on a blurry frame). This node collects
all those reads, and when the state machine says a sign is finished, it picks
the most common read for that clue and sends it to the score tracker once.

Subscribes:
    /clue_detector/read (std_msgs/String) - one read per frame with a board,
                                            '<clue type>,<clue value>',
                                            e.g. 'VICTIM,PIT CREQ'
    /sign_done          (std_msgs/Int32)  - from the state machine: clue number
                                            1-8, sent once when the robot has
                                            finished reading that sign
Publishes:
    /score_tracker      (std_msgs/String) - 'Team11,<password>,<clue number>,<VALUE>'
                                            once per clue (no spaces in VALUE)
"""

import difflib
from collections import Counter

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
from std_msgs.msg import String

from controller_pkg.team_info import TEAM_NAME, TEAM_PASSWORD


# The 8 clue types (top line of each board) and their clue location numbers,
# as listed in the competition notes. These never change; only the values do.
CLUE_LOCATION_BY_TYPE = {
    'SIZE': 1,
    'VICTIM': 2,
    'CRIME': 3,
    'TIME': 4,
    'PLACE': 5,
    'MOTIVE': 6,
    'WEAPON': 7,
    'BANDIT': 8,
}

# How similar (0-1) a read top line must be to a real clue type to count.
# 'VICTI' or 'VICTIK' -> VICTIM still count (~0.9); a garbled read from a board
# that was half hidden (e.g. 'CR') doesn't, so it can't spoil a vote.
MIN_TYPE_SIMILARITY = 0.6

# If fewer than this many reads come in while the robot is stopped at a sign,
# they are too few to trust on their own, so the vote falls back to using the
# driving reads too (a noisy vote is better than sending nothing)
MIN_STOPPED_READS = 5


class ScorePublisherNode(Node):

    def __init__(self):
        super().__init__('score_publisher_node')

        # All reads so far, for each clue number: {2: ['PITCREQ', 'PITCREQ', ...], ...}
        self.reads_by_location = {}
        for location in CLUE_LOCATION_BY_TYPE.values():
            self.reads_by_location[location] = []

        # Clue numbers already sent, so each clue is only ever sent once
        self.sent_locations = set()

        # Reads whose top line didn't match any clue type (counted for the log)
        self.ignored_read_count = 0
        # Reads set aside when the robot stopped at a sign (only for signs the state
        # machine sends on /sign_reading_start - currently just sign 2):
        # {2: ['PITCRE', 'PITCREQ', ...]}
        self.driving_reads_by_location = {}

        self.read_subscriber = self.create_subscription(
            String, '/clue_detector/read', self.read_callback, 10)
        self.sign_done_subscriber = self.create_subscription(
            Int32, '/sign_done', self.sign_done_callback, 10)
        self.sign_reading_start_subscriber = self.create_subscription(
            Int32, '/sign_reading_start', self.sign_reading_start_callback, 10)
        self.score_publisher = self.create_publisher(String, '/score_tracker', 10)

        self.get_logger().info('Score publisher started')

    def match_clue_type(self, type_text):
        """
        Finds which real clue type a read top line is.

        Input:  the top line as read, e.g. 'VICTIM' or 'VICTI' (one letter missed)
        Output: the matching clue type, e.g. 'VICTIM', or None if it isn't close
                enough to any of the 8 types
        """
        # get_close_matches returns a list of the best matches above the cutoff
        # (at most n of them), most similar first
        matches = difflib.get_close_matches(type_text, list(CLUE_LOCATION_BY_TYPE.keys()),
                                            n=1, cutoff=MIN_TYPE_SIMILARITY)
        if len(matches) == 0:
            return None
        return matches[0]

    def read_callback(self, message):
        """Runs for every read from the clue detector: files it under its clue number."""
        # 1. Split '<type>,<value>' into its two parts (split at the first comma only)
        parts = message.data.split(',', 1)
        if len(parts) != 2:
            return
        type_text = parts[0]
        value_text = parts[1]

        # 2. Spaces don't count in the score, and the score tracker wants none,
        #    so remove them before voting ('PIT CREQ' -> 'PITCREQ')
        value_no_spaces = value_text.replace(' ', '')
        if value_no_spaces == '':
            return

        # 3. Which clue is this? Ignore reads whose top line matches no clue type
        clue_type = self.match_clue_type(type_text)
        if clue_type is None:
            self.ignored_read_count += 1
            return
        location = CLUE_LOCATION_BY_TYPE[clue_type]

        # 4. Once a clue has been sent, later reads of that board don't matter
        if location in self.sent_locations:
            return

        self.reads_by_location[location].append(value_no_spaces)

    def sign_reading_start_callback(self, message):
        """Runs when the robot has stopped at a sign: sets aside the driving reads."""
        location = message.data

        if location not in self.reads_by_location:
            self.get_logger().warn('Unknown clue number on /sign_reading_start: ' + str(location))
            return
        if location in self.sent_locations:
            return

        # Move the reads so far (taken while driving, often far away and blurry)
        # out of the vote, and start an empty list for the reads taken while stopped
        self.driving_reads_by_location[location] = self.reads_by_location[location]
        self.reads_by_location[location] = []

        self.get_logger().info(
            'Clue ' + str(location) + ': robot stopped, set aside ' +
            str(len(self.driving_reads_by_location[location])) + ' driving reads')
    

    def sign_done_callback(self, message):
        """Runs when the state machine finishes a sign: votes and sends that clue."""
        location = message.data

        if location not in self.reads_by_location:
            self.get_logger().warn('Unknown clue number on /sign_done: ' + str(location))
            return
        if location in self.sent_locations:
            self.get_logger().warn('Clue ' + str(location) + ' was already sent, ignoring')
            return

        reads = self.reads_by_location[location]

        # Safety net: if this sign was read while stopped but got too few stopped
        # reads, add the driving reads back in so there is still something to vote on
        if location in self.driving_reads_by_location and len(reads) < MIN_STOPPED_READS:
            driving_reads = self.driving_reads_by_location[location]
            self.get_logger().warn(
                'Clue ' + str(location) + ': only ' + str(len(reads)) +
                ' stopped reads, using the ' + str(len(driving_reads)) + ' driving reads too')
            reads = reads + driving_reads

        # No reads at all: nothing to send (a wrong guess scores the same as no guess)
        if len(reads) == 0:
            self.get_logger().warn('Clue ' + str(location) + ': no reads, nothing sent')
            self.sent_locations.add(location)
            return

        # Vote: count how many times each value was read, and take the most common.
        # most_common() gives a list of (value, count), most common first.
        vote_counts = Counter(reads).most_common()
        winning_value, winning_count = vote_counts[0]

        # Send it to the score tracker
        score_message = String()
        score_message.data = (TEAM_NAME + ',' + TEAM_PASSWORD + ',' +
                              str(location) + ',' + winning_value)
        self.score_publisher.publish(score_message)
        self.sent_locations.add(location)

        # Log the vote, including the losing reads, so weak signs are easy to spot
        losing_reads = []
        for value, count in vote_counts[1:]:
            losing_reads.append(value + ' x' + str(count))
        if len(losing_reads) == 0:
            losing_text = 'none'
        else:
            losing_text = ', '.join(losing_reads)
        self.get_logger().info(
            'Clue ' + str(location) + ': sent ' + winning_value + '   (' +
            str(winning_count) + ' of ' + str(len(reads)) + ' reads; others: ' +
            losing_text + ')')


def main(args=None):
    rclpy.init(args=args)
    node = ScorePublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
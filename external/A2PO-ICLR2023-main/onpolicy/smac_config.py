"""Official SMAC argument parsing, separated from simulator imports."""
import argparse
from onpolicy.exp_utils.args_utils import args_str2bool

def parse_args(args, parser: argparse.ArgumentParser):
    parser.add_argument("--map_name",
                        type=str,
                        required=True,
                        help="Which smac map to run on")
    parser.add_argument("--add_move_state", type=args_str2bool, default=False)
    parser.add_argument("--add_local_obs", type=args_str2bool, default=False)
    parser.add_argument("--add_distance_state",
                        type=args_str2bool,
                        default=False)
    parser.add_argument("--add_enemy_action_state",
                        type=args_str2bool,
                        default=False)
    parser.add_argument("--add_agent_id", type=args_str2bool, default=False)
    parser.add_argument("--add_visible_state",
                        type=args_str2bool,
                        default=False)
    parser.add_argument("--add_xy_state", type=args_str2bool, default=False)
    parser.add_argument("--use_state_agent", type=args_str2bool, default=True)
    parser.add_argument("--use_mustalive", type=args_str2bool, default=True)
    parser.add_argument("--add_center_xy", type=args_str2bool, default=True)

    all_args = parser.parse_args(args)

    return all_args

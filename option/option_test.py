import argparse


def parse_bool(value):
    if value.lower() in ("true", "1", "yes", "on"):
        return True
    if value.lower() in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected a boolean value")


parser = argparse.ArgumentParser(description='Evaluation options')

# Hardware specifications
parser.add_argument('--n_threads', type=int, default=4,
                    help='number of threads for data loading')
parser.add_argument('--n_GPUs', type=int, default=1,
                    help='number of GPUs')
parser.add_argument('--seed', type=int, default=1,
                    help='random seed')

# Data specifications
parser.add_argument('--data_dir', type=str, default='datasets',
                    help='dataset directory')
parser.add_argument('--data_test', type=str, default='Set5',
                    help='test dataset name')
parser.add_argument('--ext', type=str, default='sep',
                    help='dataset file extension')
parser.add_argument('--scale', type=int, default=4,
                    help='super-resolution scale')
parser.add_argument('--rgb_range', type=int, default=255,
                    help='maximum value of RGB')
parser.add_argument('--n_colors', type=int, default=3,
                    help='number of color channels to use')

# Degradation specifications
parser.add_argument('--kernel_size', type=int, default=21,
                    help='size of blur kernels')
parser.add_argument('--blur_type_prob', nargs='+', type=float, default=[1, 0],
                    help='prob of blur type')
parser.add_argument('--blur_type_list', nargs='+', type=str, default=['iso_gaussian', 'aniso_gaussian'],
                    help='list of blur type')
parser.add_argument('--sigma_min', type=float, default=0.2,
                    help='')
parser.add_argument('--sigma_max', type=float, default=4.0,
                    help='')
parser.add_argument('--down_sample_list', nargs='+', type=str, default=['nearest', 'area', 'bilinear', 'bicubic'],
                    help='')
parser.add_argument('--down_sample_prob', nargs='+', type=float, default=[0, 0, 0, 1],
                    help='')

# pca settings
parser.add_argument('--pca_path', type=str, default='',
                    help='pca path')

# Model specifications
parser.add_argument('--window_size', nargs='+', type=int, default=[8, 32],
                    help='window_size')
parser.add_argument('--shift_mean', type=parse_bool, default=True,
                    help='subtract pixel mean from the input')
parser.add_argument('--dilation', action='store_true',
                    help='use dilated convolution')
parser.add_argument('--precision', type=str, default='single',
                    choices=('single', 'half'),
                    help='FP precision for test (single | half)')
parser.add_argument('--diff', type=parse_bool, default=True,
                    help='')

# Evaluation
parser.add_argument('--batch_size', type=int, default=1,
                    help='number of images per evaluation batch')
parser.add_argument('--model_name', type=str, default='',
                    help='model identifier for evaluation')
parser.add_argument('--save_results', type=parse_bool, default=False,
                    help='save output results')

args = parser.parse_args()

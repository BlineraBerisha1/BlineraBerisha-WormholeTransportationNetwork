"""Active ESA SpOC2 optimizer CLI and backward-compatible imports.

The working implementation is divided into solver.data, solver.evaluation,
solver.model, solver.heuristics and solver.search.
Run ``python -m solver.competitive --minutes 5`` to search.
"""
import argparse
from pathlib import Path
from solver.paths import ROOT
from solver.data.csr import CSRNetwork
from solver.heuristics.route_builder import _build_one, _node_potentials
from solver.search.alns import CompetitiveSolver


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        '--data', type=Path,
        default=ROOT/'data/database.npz'
    )

    parser.add_argument(
        '--output-dir', type=Path,
        default=ROOT/'results'
    )

    # Starting solution options
    start_mode = parser.add_mutually_exclusive_group()

    start_mode.add_argument(
        '--resume',
        type=Path,
        default=None
    )

    start_mode.add_argument(
        '--from-example',
        action='store_true',
        help='Start exclusively from the official ESA example'
    )

    parser.add_argument('--polish-only', action='store_true',
                        help='Run targeted short-bridge repair from the initial checkpoint')
    parser.add_argument('--minutes', type=float, default=10.)
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--construction-trials', type=int, default=40)
    parser.add_argument('--windows', type=int, default=12)
    parser.add_argument('--alns-trials', type=int, default=30)

    parser.add_argument(
        '--discount',
        type=float,
        default=.80,
        help='Discount factor for Lagrangian graph lookahead, 0..1'
    )

    args = parser.parse_args()

    # A polishing experiment must not overwrite the original checkpoint.
    if args.polish_only and (args.output_dir/'best_solution.npy').exists():
        parser.error('Use a new output directory with --polish-only')

    # Protect existing optimized solutions.
    if args.from_example and (args.output_dir/'best_solution.npy').exists():
        parser.error(
            'Use a new output directory with --from-example'
        )

    opt = CompetitiveSolver(
        args.data,
        args.output_dir,
        args.seed
    )

    opt.discount = args.discount

    opt.init(
        [args.resume] if args.resume is not None else [],
        from_example=args.from_example
    )

    if args.polish_only:
        import time
        from solver.search.polish import polish
        polish(opt, time.monotonic() + max(0, args.minutes)*60)
        opt._save('final_official_validation')
        print('FINAL OFFICIAL', list(map(float, opt.official(opt.best_x))), flush=True)
        return

    opt.run(
        args.minutes,
        args.construction_trials,
        args.windows,
        args.alns_trials
    )


if __name__ == '__main__':
    main()
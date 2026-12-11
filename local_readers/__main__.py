"""Run the public harness with unofficial local sample score readers."""

import sys
from unittest.mock import patch


def main():
    if sys.argv[1:2] == ['--gateway']:
        from . import register
        from gga.gateway import main as gateway_main

        del sys.argv[1]
        with register():
            gateway_main()
        return

    from gga import runner

    popen = runner.subprocess.Popen

    def launch(args, *extra, **kwargs):
        command = list(args)
        if 'gga.gateway' in command:
            index = command.index('gga.gateway')
            command[index:index + 1] = ['local_readers', '--gateway']
        return popen(command, *extra, **kwargs)

    print('Unofficial local public-sample estimates; not Kaggle scores.', flush=True)
    with patch.object(runner.subprocess, 'Popen', launch):
        runner.main()


if __name__ == '__main__':
    main()

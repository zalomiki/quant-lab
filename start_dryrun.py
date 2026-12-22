from pathlib import Path
import json
import os
import subprocess
import sys
from datetime import datetime,timezone

ROOT = Path(__file__).resolve().parent


def main():
    from status import is_alive
    runtime = ROOT/'runtime'
    runtime.mkdir(exist_ok=True)
    pidfile = runtime/'process.json'
    if pidfile.exists():
        old = json.loads(pidfile.read_text(encoding='utf-8'))
        if is_alive(old['pid']):
            import psutil
            command = ' '.join(psutil.Process(old['pid']).cmdline())
            if 'freqtrade' in command and str(ROOT).lower() in command.lower():
                print('Already running',old['pid'])
                return
    config = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    assert config['dry_run'] is True
    assert not config['exchange']['key'] and not config['exchange']['secret']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    log = ROOT/'user_data'/'logs'/f'dryrun-{stamp}.log'
    stdout = runtime/f'stdout-{stamp}.log'
    env = dict(os.environ,PYTHONUTF8='1',PYTHONPATH=str(ROOT))
    command = [sys.executable,'-m','freqtrade','trade','--config',str(ROOT/'config.json')]
    local = ROOT/'user_data'/'config.json'
    if local.exists():
        overlay = json.loads(local.read_text(encoding='utf-8'))
        assert set(overlay)=={'api_server'}, 'Local config may only override api_server'
        command += ['--config',str(local)]
    command += ['--logfile',str(log)]
    with stdout.open('ab',buffering=0) as out:
        proc = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=out,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.DETACHED_PROCESS)
    pidfile.write_text(json.dumps({'pid':proc.pid,'command':'freqtrade trade','log':str(log),'stdout':str(stdout)}),encoding='utf-8')
    print('DRYRUN_STARTED',proc.pid)


if __name__=='__main__':
    main()

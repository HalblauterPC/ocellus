"""Builds the standalone app for the system it runs on, checks it and packs it:

    python -m pip install . pyinstaller pillow
    python release/build.py          # dist/Ocellus-<version>-<system>.zip or .tar.gz

PyInstaller cannot build for another system: .github/workflows/release.yml runs this on each.
"""
import importlib.metadata
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD, DIST = ROOT / 'build' / 'release', ROOT / 'dist'
SYSTEM = {'win32': 'Windows', 'darwin': 'macOS'}.get(sys.platform, 'Linux')
CHECK_SECONDS = 180     # the first start on a fresh machine is slow


def version():
    return importlib.metadata.version('ocellus')


def freeze():
    """Runs PyInstaller; the folder to pack and the program inside it."""
    name = 'ocellus' if SYSTEM == 'Linux' else 'Ocellus'
    # a folder, not one file: that would unpack itself at each start
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--onedir',
                    '--windowed', '--name', name, '--icon', ROOT / 'ocellus' / 'icon.png',
                    '--collect-data', 'ocellus', '--osx-bundle-identifier',
                    'io.github.halblauterpc.ocellus', '--distpath', BUILD / 'dist',
                    '--workpath', BUILD / 'work', '--specpath', BUILD,
                    ROOT / 'release' / 'launch.py'], check=True)
    folder = BUILD / f'Ocellus-{version()}'
    if SYSTEM == 'macOS':
        folder.mkdir()
        shutil.move(BUILD / 'dist' / 'Ocellus.app', folder / 'Ocellus.app')
        return folder, folder / 'Ocellus.app' / 'Contents' / 'MacOS' / 'Ocellus'
    shutil.move(BUILD / 'dist' / name, folder)
    return folder, folder / (f'{name}.exe' if SYSTEM == 'Windows' else name)


def add_licenses(folder):
    target = folder / 'licenses'
    shutil.copytree(ROOT / 'release' / 'licenses', target)
    for name in ('LICENSE', 'NOTICE'):
        shutil.copy(ROOT / name, target / name)
    numpy = importlib.metadata.distribution('numpy')
    shutil.copytree(numpy.locate_file(f'numpy-{numpy.version}.dist-info/licenses'),
                    target / 'numpy')
    # python.org and GitHub keep it in one of the first two places, Debian in the third
    places = [Path(sys.base_prefix) / 'LICENSE.txt',
              Path(sysconfig.get_path('stdlib')) / 'LICENSE.txt',
              Path(f'/usr/share/doc/python3.{sys.version_info.minor}/copyright')]
    shutil.copy(next(p for p in places if p.is_file()), target / 'python.txt')


def check(program):
    """Starts the built program; a crash dialog on Windows ends in the time limit."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([program, '--self-check', folder], check=True, timeout=CHECK_SECONDS)
        written = {p.name: p.stat().st_size for p in Path(folder).iterdir()}
        for name in ('water.svg', 'water.pdf', 'water.png', 'water.jpg', 'passed'):
            if not written.get(name):
                raise RuntimeError(f'the self-check did not write {name}')
        print('self-check passed on', (Path(folder) / 'passed').read_text())


def pack(folder):
    machine = {'AMD64': 'x86_64'}.get(platform.machine(), platform.machine())
    base = DIST / f'{folder.name}-{SYSTEM}-{machine}'
    DIST.mkdir(exist_ok=True)
    if SYSTEM == 'Linux':       # zip would lose the permission to run it
        archive = base.with_name(base.name + '.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(folder, folder.name)
        return archive
    archive = base.with_name(base.name + '.zip')
    if SYSTEM == 'macOS':       # ditto keeps the links and signatures inside the app
        subprocess.run(['ditto', '-c', '-k', '--keepParent', folder, archive], check=True)
    else:
        shutil.make_archive(str(base), 'zip', folder.parent, folder.name)
    return archive


def main():
    shutil.rmtree(BUILD, ignore_errors=True)
    folder, program = freeze()
    add_licenses(folder)
    check(program)
    archive = pack(folder)
    print(f'{archive} ({archive.stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()

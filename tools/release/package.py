"""Make a solver package from a finished build.

    python tools/release/package.py --build build --output release/OpenMagFDM-Linux
        --libraries build/vcpkg_installed/x64-linux-omfdm

The package holds the 2D and the 3D solver, the shared libraries they need, the
licences, the manuals and the WebUI sources. The script ends with an error when
a program needs a library that is neither in the package nor a part of the
operating system, and when a program does not start or has another version.
"""
import argparse
import importlib.util
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROGRAMS = ('MagFDMsolver', 'MagFEM3D', 'MagVoxelizer')
FILES = ('README.md', 'CHANGELOG.md', 'LICENCE', '.node-version', 'sample_config.yaml', 'general_materials.yaml')
FOLDERS = ('docs', 'webui')
# licences of the code that is a part of this repository
OWN_LICENCES = {
    'amgcl': 'amgcl/LICENSE.md',
    'cdt': 'third_party/CDT/LICENSE',
    'nlohmann-json': 'tools/release/licences/nlohmann-json.txt',
    'picosha2': 'third_party/picosha2/LICENSE',
    'tinyexpr': 'tinyexpr/LICENSE',
}
# what every computer with the operating system has
SYSTEM = {
    'win32': re.compile(r'(api-ms-win-|ext-ms-).*|(kernel32|user32|gdi32|advapi32|shell32|ole32|oleaut32|ws2_32|wsock32|winmm|psapi|'
                        r'comdlg32|bcrypt|dbghelp|opengl32|ntdll|shlwapi|version)\.dll|winspool\.drv', re.I),
    'linux': re.compile(r'(libc|libm|libdl|librt|libpthread)\.so\.\d+|libstdc\+\+\.so\.6|libgcc_s\.so\.1|ld-linux-x86-64\.so\.2'),
    'darwin': re.compile(r'(/usr/lib/|/System/Library/).*'),
}
# the C++ and OpenMP runtime of Visual Studio, which Windows itself does not have
VISUAL_CPP = re.compile(r'(vcruntime140|msvcp140|concrt140|vcomp140)\w*\.dll', re.I)


def output_of(*command):
    return subprocess.run([str(part) for part in command], check=True, capture_output=True, text=True).stdout


def pe_imports(path):
    """The names of the DLLs in the import and the delay-load table of a Windows program."""
    data = path.read_bytes()
    pe = struct.unpack_from('<I', data, 0x3c)[0]
    if data[pe:pe + 4] != b'PE\0\0' or struct.unpack_from('<H', data, pe + 24)[0] != 0x20b:
        raise ValueError(f'{path.name} is not a 64-bit Windows program')
    sections, optional = struct.unpack_from('<H', data, pe + 6)[0], struct.unpack_from('<H', data, pe + 20)[0]
    table = [struct.unpack_from('<4I', data, pe + 24 + optional + 40 * i + 8) for i in range(sections)]

    def at(address):
        for size, start, raw_size, raw in table:
            if start <= address < start + max(size, raw_size):
                return address - start + raw
        raise ValueError(f'{path.name}: address {address:#x} is in no section')

    names = []
    # directory entry, size of a record, place of the name in it
    for entry, record, name_at in ((1, 20, 12), (13, 32, 4)):
        address = struct.unpack_from('<I', data, pe + 24 + 112 + 8 * entry)[0]
        offset = at(address) if address else None
        while offset is not None:
            name = struct.unpack_from('<I', data, offset + name_at)[0]
            if not name:
                break
            start = at(name)
            names.append(data[start:data.index(b'\0', start)].decode('ascii'))
            offset += record
    return names


def needed(path):
    if sys.platform == 'win32':
        return pe_imports(path)
    if sys.platform == 'darwin':
        lines = output_of('otool', '-L', path).splitlines()[1:]
        names = [line.split(' (')[0].strip() for line in lines]
        return [name for name in names if pathlib.PurePath(name).name != path.name]  # a library lists itself first
    return re.findall(r'\(NEEDED\).*\[(.+?)\]', output_of('readelf', '-d', path))


def visual_cpp_runtime():
    """The folders of the Visual C++ runtime that may be passed on with a program, newest first."""
    vswhere = pathlib.Path(os.environ.get('ProgramFiles(x86)', '')) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    folders = []
    for place in output_of(vswhere, '-products', '*', '-property', 'installationPath').splitlines():
        folders += pathlib.Path(place).glob('VC/Redist/MSVC/*/x64/Microsoft.VC*')
    version = re.compile(r'\d+')
    return sorted(folders, key=lambda folder: [int(n) for n in version.findall(folder.parents[1].name)], reverse=True)


def copy_libraries(package, libraries, programs):
    """Copy what the programs need, and what that needs, from the libraries of the build."""
    folder = package if sys.platform == 'win32' else package / 'lib'
    runtime = None
    seen, waiting, missing = {}, list(programs), []
    while waiting:
        path = waiting.pop()
        for reference in needed(path):
            name = pathlib.PurePath(reference).name
            if name.lower() in seen or SYSTEM[sys.platform].fullmatch(reference):
                continue
            places = [libraries / 'bin', libraries / 'lib']
            if VISUAL_CPP.fullmatch(name):
                runtime = runtime if runtime is not None else visual_cpp_runtime()
                places = runtime
            source = next((place / name for place in places if (place / name).is_file()), None)
            if source is None:
                missing.append(f'{path.name} needs {reference}')
                continue
            folder.mkdir(exist_ok=True)
            target = folder / name
            shutil.copy(source.resolve(), target)  # not the link: the package has one file under the name in use
            if sys.platform == 'linux':
                target.chmod(0o755)
                output_of('strip', '--strip-unneeded', target)
            seen[name.lower()] = target
            waiting.append(target)
    if missing:
        raise SystemExit('Not in the package and not a part of the system:\n  ' + '\n  '.join(sorted(set(missing))))
    return sorted(seen.values())


def copy_licences(package, libraries):
    folder = package / 'licences'
    folder.mkdir()
    for name, source in OWN_LICENCES.items():
        shutil.copy(ROOT / source, folder / f'{name}.txt')
    # without the tools of the build and the headers of OpenGL
    ports = [path for path in libraries.glob('share/*/copyright') if not re.match(r'vcpkg|opengl|egl', path.parent.name)]
    for path in ports:
        shutil.copy(path, folder / f'{path.parent.name}.txt')
    if not any(path.parent.name == 'opencascade' for path in ports):
        raise SystemExit('The licence of Open CASCADE was not found')
    shutil.copy(ROOT / 'tools/release/licences/README.txt', folder)


def copy_sources(package):
    """The tracked files only: a working folder can hold node_modules, results and private notes."""
    names = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z', '--', *FILES, *FOLDERS],
                           check=True, capture_output=True).stdout.decode('utf-8').split('\0')
    for name in filter(None, names):
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, target)
    absent = [name for name in (*FILES, *FOLDERS) if not (package / name).exists()]
    if absent:
        raise SystemExit(f'Missing in the package: {", ".join(absent)}')


def project_version():
    return re.search(r'project\(MagFDMsolver VERSION ([0-9.]+)', (ROOT / 'CMakeLists.txt').read_text(encoding='utf-8'))[1]


def check_programs(programs):
    """Every program starts without the build's libraries on the search path, and has the version of the release."""
    environment = {key: value for key, value in os.environ.items() if key not in ('LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH')}
    if sys.platform == 'win32':
        environment['PATH'] = str(pathlib.Path(os.environ['SystemRoot']) / 'System32')
    for program in programs:
        run = subprocess.run([str(program), '--version'], capture_output=True, text=True, timeout=60, env=environment)
        words = run.stdout.split()
        if run.returncode or not words or words[-1] != project_version():
            raise SystemExit(f'{program.name} --version: exit code {run.returncode}, {(run.stdout + run.stderr).strip()!r}')
        print(run.stdout.strip())
        if program.stem == 'MagFEM3D':
            able = json.loads(subprocess.run([str(program), '--capabilities'], capture_output=True, encoding='utf-8', timeout=60, env=environment).stdout)
            if not able['image_sections'] or not able['cad_sections']:
                raise SystemExit(f'MagFEM3D was built without images or CAD models: {able}')


def pack(package):
    """OpenMagFDM-Linux -> OpenMagFDM-Linux-x86_64.tar.gz and so on, with the folder as the only entry at the top."""
    if sys.platform == 'win32':
        archive = package.with_name(package.name + '-x86_64.zip')
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
            for path in sorted(package.rglob('*')):
                bundle.write(path, path.relative_to(package.parent))
        return archive

    def nobody(entry):
        entry.uid = entry.gid = 0
        entry.uname = entry.gname = 'root'
        return entry
    archive = package.with_name(package.name + ('-arm64.tar.gz' if sys.platform == 'darwin' else '-x86_64.tar.gz'))
    with tarfile.open(archive, 'w:gz') as bundle:
        bundle.add(package, package.name, filter=nobody)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--build', type=pathlib.Path, required=True, help='build folder of CMake, already built')
    parser.add_argument('--libraries', type=pathlib.Path, required=True, help='vcpkg_installed/<triplet> of that build')
    parser.add_argument('--output', type=pathlib.Path, required=True, help='new folder; the archive is written beside it')
    parser.add_argument('--config', default='Release')
    parser.add_argument('--cmake', default='cmake')
    options = parser.parse_args()
    package = options.output.resolve()
    if package.exists():
        raise SystemExit(f'{package} exists already')
    package.mkdir(parents=True)

    copy_sources(package)
    suffix = '.exe' if sys.platform == 'win32' else ''
    with tempfile.TemporaryDirectory() as installed:
        # installing sets the search path for the libraries that the package needs
        strip = [] if sys.platform == 'win32' else ['--strip']
        output_of(options.cmake, '--install', options.build, '--config', options.config, '--prefix', installed, *strip)
        for name in PROGRAMS:
            shutil.copy(pathlib.Path(installed) / 'bin' / (name + suffix), package)
    programs = [package / (name + suffix) for name in PROGRAMS]
    libraries = copy_libraries(package, options.libraries.resolve(), programs)
    if sys.platform == 'darwin':
        for path in (*libraries, *programs):  # Apple's processors run signed code only, and an edit voids the signature
            output_of('codesign', '--force', '--sign', '-', path)
    copy_licences(package, options.libraries.resolve())

    spec = importlib.util.spec_from_file_location('stage', ROOT / 'tools/stage-release.py')
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    stage.stage(package)

    check_programs(programs)
    print('Libraries:', ' '.join(path.name for path in libraries))
    if sys.platform == 'linux':
        versions = {tuple(map(int, found.split('.'))) for path in (*libraries, *programs)
                    for found in re.findall(r'\bGLIBC_([0-9.]+)', output_of('readelf', '-V', path))}
        print('Needs glibc', '.'.join(map(str, max(versions))))
    archive = pack(package)
    print(f'{archive} ({archive.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()

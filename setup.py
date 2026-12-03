import os
import os.path as osp
import platform
import shutil
import sys
import warnings
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py

DYFLOW_BUNDLE = 'dyflow_bundle_vitpose'
DYFLOW_VERSION = '1.0.0'
DYFLOW_LAUNCHER = '''"""Run an entry point from the installed DYFlow ViTPose wheel."""

import os
import runpy
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    scripts = {"run_vitpose.py", "visualize_vitpose.py"}
    if len(sys.argv) < 2 or sys.argv[1] not in scripts:
        raise SystemExit("Expected run_vitpose.py or visualize_vitpose.py")
    script = root / sys.argv[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
'''


class BuildDYFlowBundle(build_py):
    """Create the DYFlow package in the build directory."""

    def find_package_modules(self, package, package_dir):
        # The package metadata lives at the root, but no root modules are implicit.
        return []

    @staticmethod
    def runtime_files():
        files = [Path(name) for name in ('run_vitpose.py', 'visualize_vitpose.py', 'LICENSE')]
        for directory in ('configs', 'mmpose', 'mmcv_custom'):
            files.extend(path for path in sorted(Path(directory).rglob('*.py'))
                         if '__pycache__' not in path.parts and '.mim' not in path.parts)
        return files

    def get_source_files(self):
        return super().get_source_files() + [str(path) for path in self.runtime_files()]

    def run(self):
        super().run()
        bundle = Path(self.build_lib) / DYFLOW_BUNDLE
        self.mkpath(str(bundle))
        if not self.dry_run:
            version = self.distribution.get_version()
            (bundle / '__init__.py').write_text(f'__version__ = {version!r}\n', encoding='utf-8')
            (bundle / '__main__.py').write_text(DYFLOW_LAUNCHER, encoding='utf-8')
        for source in self.runtime_files():
            target = bundle / source
            self.mkpath(str(target.parent))
            self.copy_file(str(source), str(target))


def setup_dyflow():
    setup(
        name='dyflow-vitpose',
        version=os.environ.get('DYFLOW_VITPOSE_VERSION', DYFLOW_VERSION),
        python_requires='>=3.10',
        license='Apache-2.0',
        packages=[DYFLOW_BUNDLE],
        package_dir={DYFLOW_BUNDLE: '.'},
        cmdclass={'build_py': BuildDYFlowBundle},
        options={'build': {'build_base': 'build/dyflow-vitpose'}},
    )


def readme():
    with open('README.md', encoding='utf-8') as f:
        content = f.read()
    return content


version_file = 'mmpose/version.py'


def get_version():
    namespace = {}
    with open(version_file, 'r') as f:
        exec(compile(f.read(), version_file, 'exec'), namespace)

    # return short version for sdist
    if 'sdist' in sys.argv or 'bdist_wheel' in sys.argv:
        return namespace['short_version']
    else:
        return namespace['__version__']


def parse_requirements(fname='requirements.txt', with_version=True):
    """Parse the package dependencies listed in a requirements file but strips
    specific versioning information.

    Args:
        fname (str): path to requirements file
        with_version (bool, default=False): if True include version specs

    Returns:
        List[str]: list of requirements items

    CommandLine:
        python -c "import setup; print(setup.parse_requirements())"
    """
    import re
    import sys
    from os.path import exists
    require_fpath = fname

    def parse_line(line):
        """Parse information from a line in a requirements text file."""
        if line.startswith('-r '):
            # Allow specifying requirements in other files
            target = line.split(' ')[1]
            for info in parse_require_file(target):
                yield info
        else:
            info = {'line': line}
            if line.startswith('-e '):
                info['package'] = line.split('#egg=')[1]
            elif '@git+' in line:
                info['package'] = line
            else:
                # Remove versioning from the package
                pat = '(' + '|'.join(['>=', '==', '>']) + ')'
                parts = re.split(pat, line, maxsplit=1)
                parts = [p.strip() for p in parts]

                info['package'] = parts[0]
                if len(parts) > 1:
                    op, rest = parts[1:]
                    if ';' in rest:
                        # Handle platform specific dependencies
                        # http://setuptools.readthedocs.io/en/latest/setuptools.html#declaring-platform-specific-dependencies
                        version, platform_deps = map(str.strip,
                                                     rest.split(';'))
                        info['platform_deps'] = platform_deps
                    else:
                        version = rest  # NOQA
                    info['version'] = (op, version)
            yield info

    def parse_require_file(fpath):
        with open(fpath, 'r') as f:
            for line in f.readlines():
                line = line.strip()
                if line and not line.startswith('#'):
                    for info in parse_line(line):
                        yield info

    def gen_packages_items():
        if exists(require_fpath):
            for info in parse_require_file(require_fpath):
                parts = [info['package']]
                if with_version and 'version' in info:
                    parts.extend(info['version'])
                if not sys.version.startswith('3.4'):
                    # apparently package_deps are broken in 3.4
                    platform_deps = info.get('platform_deps')
                    if platform_deps is not None:
                        parts.append(';' + platform_deps)
                item = ''.join(parts)
                yield item

    packages = list(gen_packages_items())
    return packages


def add_mim_extension():
    """Add extra files that are required to support MIM into the package.

    These files will be added by creating a symlink to the originals if the
    package is installed in `editable` mode (e.g. pip install -e .), or by
    copying from the originals otherwise.
    """

    # parse installment mode
    if 'develop' in sys.argv:
        # installed by `pip install -e .`
        if platform.system() == 'Windows':
            mode = 'copy'
        else:
            mode = 'symlink'
    elif 'sdist' in sys.argv or 'bdist_wheel' in sys.argv:
        # installed by `pip install .`
        # or create source distribution by `python setup.py sdist`
        mode = 'copy'
    else:
        return

    filenames = ['scripts', 'tools', 'configs']
    repo_path = osp.dirname(__file__)
    mim_path = osp.join(repo_path, 'mmpose', '.mim')
    os.makedirs(mim_path, exist_ok=True)

    for filename in filenames:
        if osp.exists(filename):
            src_path = osp.join(repo_path, filename)
            tar_path = osp.join(mim_path, filename)

            if osp.isfile(tar_path) or osp.islink(tar_path):
                os.remove(tar_path)
            elif osp.isdir(tar_path):
                shutil.rmtree(tar_path)

            if mode == 'symlink':
                src_relpath = osp.relpath(src_path, osp.dirname(tar_path))
                os.symlink(src_relpath, tar_path)
            elif mode == 'copy':
                if osp.isfile(src_path):
                    shutil.copyfile(src_path, tar_path)
                elif osp.isdir(src_path):
                    shutil.copytree(src_path, tar_path)
                else:
                    warnings.warn(f'Cannot copy file {src_path}.')
            else:
                raise ValueError(f'Invalid mode {mode}')


def setup_mmpose():
    add_mim_extension()
    setup(
        name='mmpose',
        version=get_version(),
        description='OpenMMLab Pose Estimation Toolbox and Benchmark.',
        author='MMPose Contributors',
        author_email='openmmlab@gmail.com',
        keywords='computer vision, pose estimation',
        long_description=readme(),
        long_description_content_type='text/markdown',
        packages=find_packages(exclude=('configs', 'tools', 'tests', DYFLOW_BUNDLE)),
        include_package_data=True,
        package_data={'mmpose.ops': ['*/*.so']},
        classifiers=[
            'Development Status :: 4 - Beta',
            'License :: OSI Approved :: Apache Software License',
            'Operating System :: OS Independent',
            'Programming Language :: Python :: 3',
            'Programming Language :: Python :: 3.5',
            'Programming Language :: Python :: 3.6',
            'Programming Language :: Python :: 3.7',
            'Programming Language :: Python :: 3.8',
            'Programming Language :: Python :: 3.9',
        ],
        url='https://github.com/open-mmlab/mmpose',
        license='Apache License 2.0',
        install_requires=parse_requirements('requirements/runtime.txt'),
        extras_require={
            'tests': parse_requirements('requirements/tests.txt'),
            'build': parse_requirements('requirements/build.txt'),
            'runtime': parse_requirements('requirements/runtime.txt')
        },
        zip_safe=False)


if __name__ == '__main__':
    package = os.environ.get('VITPOSE_PACKAGE', 'dyflow')
    if package == 'dyflow':
        setup_dyflow()
    elif package == 'mmpose':
        setup_mmpose()
    else:
        raise SystemExit(f'Unknown VITPOSE_PACKAGE: {package!r}')

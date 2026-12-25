"""Every place that names the version of the release names the same one (and the pushed tag, in a release run)."""
import json
import os
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def text(name):
    return (ROOT / name).read_text(encoding='utf-8')


class ReleaseVersionsTest(unittest.TestCase):
    def setUp(self):
        self.version = re.search(r'project\(MagFDMsolver VERSION ([0-9.]+)', text('CMakeLists.txt'))[1]

    def heading(self):
        """Version and date of the first entry of the changelog."""
        return re.search(r'(?m)^## (.+?)(?: — (.*))?$', text('CHANGELOG.md')).groups()

    def test_programs_and_manifests(self):
        found = {
            'solver3d/CMakeLists.txt': re.search(r'project\(\w+ VERSION ([0-9.]+)', text('solver3d/CMakeLists.txt'))[1],
            'tools/voxelizer/CMakeLists.txt': re.search(r'project\(\w+ VERSION ([0-9.]+)', text('tools/voxelizer/CMakeLists.txt'))[1],
        }
        for name in ('vcpkg.json', 'tools/voxelizer/vcpkg.json', 'webui/package.json', 'webui/package-lock.json'):
            found[name] = json.loads(text(name))['version']
        found['webui/package-lock.json (packages)'] = json.loads(text('webui/package-lock.json'))['packages']['']['version']
        self.assertEqual(found, dict.fromkeys(found, self.version))

    def test_notes_and_manuals(self):
        notes = f'docs/releases/RELEASE_NOTES_v{self.version}.md'
        self.assertTrue((ROOT / notes).is_file(), notes)
        for name in ('README.md', 'docs/README.md', 'docs/CLI.md', 'docs/CONFIGURATION.md', 'docs/MCP_INTEGRATION.md',
                     'docs/OPERATIONS.md', 'docs/REST_API.md', 'webui/README.md'):
            self.assertIn(f'v{self.version}', text(name), name)
        self.assertEqual(self.heading()[0], self.version)

    def test_same_libraries_for_the_voxelizer_alone(self):
        self.assertEqual(*(json.loads(text(name))['builtin-baseline'] for name in ('vcpkg.json', 'tools/voxelizer/vcpkg.json')))

    @unittest.skipUnless(os.environ.get('GITHUB_REF_TYPE') == 'tag', 'only for a pushed tag')
    def test_tag(self):
        self.assertEqual(os.environ['GITHUB_REF_NAME'], f'v{self.version}')
        self.assertRegex(self.heading()[1], r'^\d{4}-\d\d-\d\d$', 'the changelog needs the date of the release')


if __name__ == '__main__':
    unittest.main()

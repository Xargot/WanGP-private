# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import copy
import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from shared.authentication.web import COOKIE, WebAuthentication, WebAuthMiddleware
from shared.deepy.gallery import Gallery
from shared.deepy.workspace_viewer import WorkspaceViewer
from shared.deepy.workspace_viewer_api import mount_workspace_viewer, open_file_manager
from shared.utils.gallery_sources import gallery_state_defaults
from shared.utils.workspace_storage import OUTPUT_KEYS, output_config


ROUTE = '/deepy_api/workspace_viewer/native_files'
DELETE_ROUTE = '/deepy_api/workspace_viewer/delete'
ORIGIN = {'Origin': 'http://localhost:7861'}


class WorkspaceFileManagerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = {key: str(self.root / key) for key in OUTPUT_KEYS}
        for path in self.config.values():
            Path(path).mkdir()
        self.dedicated = self.root / 'dedicated'
        self.dedicated.mkdir()
        self.gen = gallery_state_defaults()
        self.service = SimpleNamespace(
            workspace_id='active', _state={'gen': self.gen}, _mutation_lock=RLock(), gallery_lock=RLock(),
            _deps=SimpleNamespace(get_server_config=lambda: {'clear_file_list': 10}),
            gallery=Gallery.__new__(Gallery), workspaces=SimpleNamespace(media_dir=lambda workspace: None),
        )
        self.service.workspace_output_config = lambda workspace: output_config(self.config, binding=(self.service, workspace))
        self.service.workspace_viewer = WorkspaceViewer(self.service)
        self.opener = self.enterContext(patch('shared.deepy.workspace_viewer_api.open_file_manager'))
        self.enterContext(patch('shared.deepy.workspace_viewer_api.shutil.which', return_value='/usr/bin/xdg-open'))
        self.app = FastAPI()
        self.auth = WebAuthentication('test-only-passphrase')
        self.auth.sessions['valid-session'] = time.monotonic() + 60
        self.app.add_middleware(WebAuthMiddleware, auth=self.auth)
        self.app.add_exception_handler(ValueError, self.invalid_value)
        mount_workspace_viewer(self.app, self.service)
        self.local = self.client()

    @staticmethod
    async def invalid_value(_request: Request, error: ValueError):
        return JSONResponse({'detail': str(error)}, status_code=400)

    def client(self, *, ip='127.0.0.1', url='http://localhost:7861', authenticated=True):
        return TestClient(self.app, base_url=url, client=(ip, 12345),
                          cookies={COOKIE: 'valid-session'} if authenticated else None)

    def post(self, payload, *, client=None, headers=None):
        headers = ORIGIN if headers is None else headers
        return (client or self.local).post(ROUTE, json={'workspace': 'active', **payload}, headers=headers)

    def deletion_fixture(self, *paths):
        self.gen.update(file_list=list(map(str, paths)), file_settings_list=[{} for _ in paths], selected=0)
        galleries = {key: copy.deepcopy(self.gen) for key in ('active', 'other')}
        store = self.service.workspaces
        store.lock = RLock()
        store.catalog = lambda: [{'id': key} for key in galleries]
        store.get = lambda key: {'gallery': galleries[key]}
        store.save = lambda key, gallery, retain_missing: galleries.update({key: gallery})
        self.service.require_idle = Mock()
        self.service.host_changed = Mock()
        self.service.publish = Mock()
        self.service.gallery_snapshot = Mock()
        catalog = self.service.workspace_viewer._catalog('video')
        payload = {'workspace': 'active', 'source': 'video', 'revision': catalog['revision'],
                   'keys': [catalog['entries'][0]['key']]}
        return galleries, payload

    def test_open_uses_shared_media_type_and_dedicated_workspace_output(self):
        self.assertEqual(self.local.get(ROUTE).json(), {'available': True, 'local': True})
        paths = {'image': Path(self.config['image_save_path']) / 'still.png', 'video': Path(self.config['save_path']) / 'clip.mp4'}
        self.gen['file_list'] = [str(path) for path in paths.values()]
        for selected, key in enumerate(('image_save_path', 'save_path')):
            self.gen['selected'] = selected
            self.assertEqual(self.post({'action': 'open'}).json(), {'opened': True})
            self.opener.assert_called_with(Path(self.config[key]), reveal=False)
        for source, key in (('audio', 'audio_save_path'), ('mesh', 'mesh_save_path'), ('world', 'save_path')):
            self.gen['current_gallery_source'] = source
            self.assertEqual(self.post({'action': 'open'}).status_code, 200)
            self.opener.assert_called_with(Path(self.config[key]), reveal=False)
        self.service.workspaces.media_dir = lambda workspace: self.dedicated if workspace == 'active' else None
        self.assertEqual(self.post({'action': 'open'}).status_code, 200)
        self.opener.assert_called_with(self.dedicated, reveal=False)
        self.gen['current_gallery_source'] = 'video'
        self.gen['selected'] = None
        self.assertEqual(self.post({'action': 'open'}).status_code, 200)
        self.opener.assert_called_with(self.dedicated, reveal=False)

    def test_reveal_resolves_current_selection_and_opaque_workspace_key(self):
        path = Path(self.config['save_path']) / 'shot, 01.mp4'
        path.touch()
        self.gen['file_list'] = [str(path)]
        self.gen['selected'] = 0
        self.assertEqual(self.post({'action': 'reveal'}).status_code, 200)
        self.opener.assert_called_once_with(path, reveal=True)
        key = self.service.workspace_viewer._catalog('video')['entries'][0]['key']
        self.assertEqual(self.post({'action': 'reveal', 'source': 'video', 'key': key}).status_code, 200)
        self.assertEqual(self.opener.call_count, 2)
        self.assertEqual(self.post({'action': 'reveal', 'source': 'video', 'key': 'stale'}).status_code, 400)
        self.assertEqual(self.post({'action': 'reveal', 'workspace': 'other'}).status_code, 400)
        self.assertEqual(self.opener.call_count, 2)

    def test_reveal_rejects_outside_missing_and_client_supplied_paths(self):
        outside = self.root / 'outside.mp4'
        outside.touch()
        missing = Path(self.config['save_path']) / 'missing.mp4'
        self.gen['file_list'] = [str(outside), str(missing)]
        for selected in (0, 1):
            self.gen['selected'] = selected
            self.assertEqual(self.post({'action': 'reveal'}).status_code, 400)
        self.assertEqual(self.post({'action': 'reveal', 'path': str(outside)}).status_code, 422)
        self.opener.assert_not_called()

    def test_eject_keeps_asset_and_delete_removes_disk_file_and_gallery_references(self):
        output = Path(self.config['save_path'])
        asset = output / 'shot.mp4'
        metadata = output / 'shot.json'
        own_preview = output / 'shot_preview.png'
        other_asset = output / 'shot_other.mp4'
        ledger = output / 'shot.mp4.wangp-files.json'
        for file in (asset, metadata, own_preview, other_asset):
            file.touch()
        ledger.write_text('[".json", "_preview.png", "_other.mp4"]', encoding='utf-8')
        _, selection = self.deletion_fixture(asset, other_asset)
        eject = self.local.post('/deepy_api/workspace_viewer/eject', json=selection, headers=ORIGIN)
        self.assertEqual(eject.status_code, 200)
        self.assertTrue(asset.is_file())
        self.assertTrue(metadata.is_file())
        self.assertEqual(self.gen['file_list'], [str(other_asset)])

        galleries, selection = self.deletion_fixture(asset, other_asset)
        deleted = self.local.post(DELETE_ROUTE, json={**selection, 'confirmed': True}, headers=ORIGIN)
        self.assertEqual(deleted.json(), {'count': 1, 'errors': []})
        self.assertFalse(any(file.exists() for file in (asset, metadata, own_preview, ledger)))
        self.assertTrue(other_asset.is_file())
        self.assertEqual(self.gen['file_list'], [str(other_asset)])
        self.assertEqual([gallery['file_list'] for gallery in galleries.values()], [[str(other_asset)]] * 2)

    def test_delete_rejects_unconfirmed_remote_stale_and_outside_paths(self):
        asset = Path(self.config['save_path']) / 'shot.mp4'
        outside = self.root / 'outside.mp4'
        for path in (asset, outside):
            path.touch()
        _, selection = self.deletion_fixture(asset, outside)
        for client, changes, status in (
            (self.local, {}, 400),
            (self.local, {'confirmed': 'true'}, 422),
            (self.local, {'confirmed': True, 'revision': 'old'}, 400),
            (self.local, {'confirmed': True, 'keys': [str(asset)]}, 400),
            (self.client(ip='192.0.2.10'), {'confirmed': True}, 403),
            (self.client(authenticated=False), {'confirmed': True}, 401),
        ):
            with self.subTest(changes=changes, status=status):
                response = client.post(DELETE_ROUTE, json={**selection, **changes}, headers=ORIGIN)
                self.assertEqual(response.status_code, status)
                self.assertTrue(asset.is_file())
        outside_key = self.service.workspace_viewer._catalog('video')['entries'][1]['key']
        response = self.local.post(DELETE_ROUTE, json={**selection, 'keys': [*selection['keys'], outside_key], 'confirmed': True}, headers=ORIGIN)
        self.assertEqual(response.status_code, 400)
        self.assertTrue(asset.is_file(), 'Validate every target before removing the first file.')
        self.assertTrue(outside.is_file())

    def test_delete_reports_locked_file_without_removing_its_companions_or_entry(self):
        asset = Path(self.config['save_path']) / 'locked.mp4'
        companion = asset.with_suffix('.json')
        for path in (asset, companion):
            path.touch()
        _, selection = self.deletion_fixture(asset)
        unlink = Path.unlink

        def locked(path, *args, **kwargs):
            if path == asset:
                raise PermissionError(13, 'File is locked')
            return unlink(path, *args, **kwargs)

        with patch.object(Path, 'unlink', locked):
            response = self.local.post(DELETE_ROUTE, json={**selection, 'confirmed': True}, headers=ORIGIN)
        self.assertEqual(response.json(), {'count': 0, 'errors': ['locked.mp4: File is locked']})
        self.assertTrue(asset.is_file())
        self.assertTrue(companion.is_file())
        self.assertEqual(self.gen['file_list'], [str(asset)])

    def test_requires_local_peer_authority_same_origin_and_login(self):
        for client, headers, status in (
            (self.client(ip='192.0.2.10'), {'Origin': 'http://localhost:7861'}, 403),
            (self.client(url='http://wan.example:7861'), {'Origin': 'http://wan.example:7861'}, 403),
            (self.local, {'Origin': 'http://localhost:7861', 'X-Forwarded-For': '192.0.2.10'}, 403),
            (self.local, {'Origin': 'http://localhost:7861', 'Sec-Fetch-Site': 'cross-site'}, 403),
            (self.local, {'Origin': 'http://another.example'}, 403),
            (self.local, {}, 403),
            (self.client(authenticated=False), {'Origin': 'http://localhost:7861'}, 401),
        ):
            with self.subTest(client=client.base_url, headers=headers, status=status):
                self.assertEqual(self.post({'action': 'open'}, client=client, headers=headers).status_code, status)
        self.opener.assert_not_called()

    def test_windows_uses_folder_verb_and_passes_the_exact_file_to_explorer(self):
        file = Path(self.config['image_save_path']) / 'still, 01.png'
        windows = self.root / 'Windows'
        with patch('shared.deepy.workspace_viewer_api.sys.platform', 'win32'), patch.dict(os.environ, {'WINDIR': str(windows)}), \
             patch('shared.deepy.workspace_viewer_api.os.startfile', create=True) as startfile, \
             patch('shared.deepy.workspace_viewer_api.subprocess.Popen') as launch:
            open_file_manager(file.parent, reveal=False)
            open_file_manager(file, reveal=True)
        startfile.assert_called_once_with(file.parent, 'explore')
        launch.assert_called_once_with([str(windows / 'explorer.exe'), '/select,', str(file)])

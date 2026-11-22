# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Native Gradio workspace viewer routes; not mounted by standalone Deepy."""
import os
import shutil
import subprocess
import sys
from ipaddress import ip_address
from typing import Literal
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import File, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt
from starlette.concurrency import run_in_threadpool

from shared.deepy.gallery import _AUDIO_EXTENSIONS, _IMAGE_EXTENSIONS, _VIDEO_EXTENSIONS
from shared.deepy.voice import save_upload
from shared.utils.gallery_sources import MESH_IMPORT_EXTENSIONS, SOURCES
from shared.utils.media_imports import persist_gallery_import

GallerySourceId = Literal[tuple(SOURCES)]


class ViewerAction(BaseModel):
    workspace: str
    source: GallerySourceId
    revision: str
    keys: list[str] = Field(min_length=1)
    before: str | None = None
    edge: Literal['start'] | None = None
    target: str | None = None
    name: str = ''
    confirmed: StrictBool = False


class ViewerPage(BaseModel):
    workspace: str
    source: GallerySourceId = 'video'
    page: int = Field(default=0, ge=0)
    selected: list[str] = Field(default_factory=list)
    initial: bool = False


class ViewerRetention(BaseModel):
    days: StrictInt


class ViewerProtection(BaseModel):
    workspace: str
    protected: StrictBool


class ViewerMigration(BaseModel):
    workspace: str
    mode: Literal['shared', 'dedicated']
    folder: str | None = None
    confirmed: StrictBool = False


class ViewerNativeFiles(BaseModel):
    model_config = ConfigDict(extra='forbid')
    workspace: str
    action: Literal['open', 'reveal']
    source: GallerySourceId | None = None
    key: str | None = None


def local_file_manager_client(request):
    # A forwarded request may arrive from a loopback proxy. The browser's
    # authority must also be local, including on installations with LAN access.
    if request.client is None or any(name == 'forwarded' or name == 'via' or name.startswith('x-forwarded-') for name in request.headers):
        return False
    try:
        peer = ip_address(request.client.host)
        host = request.url.hostname
        if not peer.is_loopback or not (host == 'localhost' or ip_address(host).is_loopback):
            return False
    except ValueError:
        return False
    return request.method == 'GET' or (
        request.headers.get('origin') == f'{request.url.scheme}://{request.url.netloc}'
        and request.headers.get('sec-fetch-site', 'same-origin') == 'same-origin'
    )


def open_file_manager(path, *, reveal):
    if sys.platform == 'win32':
        if reveal:
            subprocess.Popen([str(Path(os.environ['WINDIR']) / 'explorer.exe'), '/select,', str(path)])
        else:
            os.startfile(path, 'explore')
    elif sys.platform == 'darwin':
        subprocess.Popen(['/usr/bin/open', *(['-R'] if reveal else []), str(path)])
    else:
        subprocess.Popen(['xdg-open', str(path.parent if reveal else path)])


def mount_workspace_viewer(app, service):
    viewer = service.workspace_viewer

    @app.get('/deepy_api/workspace_viewer/native_files')
    def native_files_availability(request: Request):
        local = local_file_manager_client(request)
        available = local and (sys.platform in ('win32', 'darwin') or shutil.which('xdg-open') is not None)
        return {'available': available, 'local': local}

    @app.post('/deepy_api/workspace_viewer/native_files')
    def native_files(request: Request, payload: ViewerNativeFiles):
        if not native_files_availability(request)['available']:
            raise HTTPException(403, 'The file manager is available only to an authorized local client.')
        reveal = payload.action == 'reveal'
        if payload.key is not None and (not reveal or payload.source is None):
            raise HTTPException(400, 'Select a media item in its gallery.')
        path = viewer.file_manager_target(payload.workspace, payload.source, payload.key, reveal=reveal)
        try:
            open_file_manager(path, reveal=reveal)
        except OSError as error:
            raise HTTPException(503, 'Could not open the native file manager.') from error
        return {'opened': True}

    @app.post('/deepy_api/workspace_viewer/storage')
    def storage(payload: ViewerMigration):
        return viewer.migrate(**payload.model_dump())

    @app.get('/deepy_api/workspace_viewer')
    def page(workspace: str, source: GallerySourceId = 'video', page: int = Query(0, ge=0)):
        return viewer.page(workspace, source, page)

    @app.post('/deepy_api/workspace_viewer')
    def selected_page(payload: ViewerPage):
        return viewer.page(**payload.model_dump())

    @app.get('/deepy_api/workspace_viewer/retention')
    def retention():
        return viewer.retention()

    @app.post('/deepy_api/workspace_viewer/retention')
    def save_retention(payload: ViewerRetention):
        return viewer.retention(payload.days)

    @app.post('/deepy_api/workspace_viewer/protection')
    def protection(payload: ViewerProtection):
        return viewer.protect(payload.workspace, payload.protected)

    @app.get('/deepy_api/workspace_viewer/info')
    def info(workspace: str, source: GallerySourceId, key: str):
        return viewer.info(workspace, source, key)

    @app.get('/deepy_api/workspace_viewer/player')
    def player(workspace: str, source: GallerySourceId, key: str):
        return viewer.player(workspace, source, key)

    @app.get('/deepy_api/workspace_viewer/thumbnail')
    async def thumbnail(workspace: str, source: GallerySourceId, key: str):
        from shared.deepy.thumbnails import render_thumbnail
        path = await run_in_threadpool(viewer.thumbnail_path, workspace, source, key)
        if service.gallery._detect_media_type(path) not in ('image', 'video', '3d', 'world', 'app'):
            raise HTTPException(400, 'This media has no image preview.')
        try:
            image = await render_thumbnail(path)
        except FileNotFoundError:
            raise HTTPException(404, 'Media file not found.')
        if not image:
            raise HTTPException(404, 'Preview unavailable.')
        # The RAM cache also validates companions replaced without changing the asset.
        return Response(image, media_type='image/jpeg', headers={'Cache-Control': 'private, no-store'})

    @app.post('/deepy_api/workspace_viewer/import')
    async def upload(workspace: str, file: UploadFile = File(...)):
        # The target is captured before uploading: never import into a workspace
        # selected by another browser while this upload was in flight.
        output = Path(service.workspace_output_config(workspace)['save_path'])
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.import-', dir=output) as temporary:
            source = await save_upload(file, Path(temporary), limit=1024 * 1024 * 1024, extensions=_IMAGE_EXTENSIONS | _VIDEO_EXTENSIONS | _AUDIO_EXTENSIONS | set(MESH_IMPORT_EXTENSIONS), preserve_filename=True)
            def add():
                with service._mutation_lock:
                    if workspace != service.workspace_id:
                        raise ValueError('The active workspace changed during upload. Please try again.')
                    if source.suffix.lower() in MESH_IMPORT_EXTENSIONS:
                        from shared.utils.mesh_outputs import import_mesh_file
                        path, reused = import_mesh_file(str(source), service.workspace_output_config(workspace)['mesh_save_path'])
                    else:
                        path, reused = persist_gallery_import(source, output, move=True)
                    try:
                        media_id = service.import_media(path, context='gallery')
                    except Exception:
                        if not reused:
                            Path(path).unlink(missing_ok=True)
                        raise
                    return {'id': media_id, 'reused': reused, 'filename': Path(path).name}
            return await run_in_threadpool(add)

    @app.post('/deepy_api/workspace_viewer/{action}')
    def action(request: Request, action: Literal['reorder', 'eject', 'delete', 'copy', 'move', 'archive'], payload: ViewerAction):
        if action == 'delete' and not local_file_manager_client(request):
            raise HTTPException(403, 'Permanent deletion is available only to an authorized local client.')
        return viewer.action(action, payload.model_dump())

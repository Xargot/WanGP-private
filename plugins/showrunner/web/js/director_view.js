// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Director Mode workspace (Phase 1-3): hierarchy tree (Bible / Scenes / Shots), 4-track shot beat editor,
// visual previs slots (storyboard / start & end keyframes) + Reference Strategy Advisor, embedded Animatic
// playback (shared Sequencer), continuity inspector, autonomy control, and staged proposal diff review.
import { state, actions } from './app.js';
import { api } from './api.js';
import { icon, esc, toast, confirmDialog, formatDuration, formatTime, pickFiles } from './ui.js';
import { Sequencer, segments } from './sequencer.js';

const TRACKS = [
  ['actions', 'Action', 'dm-t-action'],
  ['camera_track', 'Camera', 'dm-t-camera'],
  ['expression_track', 'Expression', 'dm-t-expr'],
  ['audio_track', 'Audio', 'dm-t-audio'],
];
const PREVIS_SLOTS = [
  ['storyboard', 'Rough Storyboard', 'Fast composition & blocking frame'],
  ['start_keyframe', 'Start Keyframe', 'Opening pose & lighting anchor'],
  ['end_keyframe', 'End Keyframe', 'Closing pose & composition anchor'],
];
const IMAGE_ACCEPT = 'image/png,image/jpeg,image/webp,image/bmp';
const REPETITIONS = ['once', 'hold', 'continuous', 'repeat'];
const AUDIO_KINDS = ['music', 'vocals', 'dialogue', 'sfx'];
const AUTONOMY = [['supervised', 'Supervised'], ['collaborative', 'Collaborative'], ['autonomous', 'Autonomous']];
const CONT_MODES = [['continuous', 'Continuous'], ['cut', 'Intentional cut'], ['time_jump', 'Time jump']];

function fmtVal(value) {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

export function mountDirectorView(container, initialDoc) {
  let doc = initialDoc;
  const initialShot = (state.focus && doc.shots.some(s => s.id === state.focus)) ? state.focus : doc.shots[0]?.id;
  let selection = { kind: initialShot ? 'shot' : 'bible', id: initialShot || 'environments' };
  let selectedBeat = null; // { track, id }
  let showProposals = false;
  let showPackage = false;
  let packagePreview = null;
  let packageState = null;
  let packageSeq = 0;
  let packageTimer = null;
  let handoffPackage = true;
  let promptPreview = null;
  let showAnimatic = false;
  let animaticIncludeTakes = null; // null = auto (false if no takes yet, true if shots already have takes)
  let animaticSeq = null;
  let animaticSongKey = '';
  let animaticSegSig = '';
  let animaticTime = 0;
  let animaticKeyHandler = null;
  let validation = { timing: [], continuity: [], capabilities: [] };
  let validatedRev = -1;
  let validationSig = '';
  let validationTimer = null;
  let refsCache = { rev: -1, byShot: new Map() };
  const busyPrevis = new Set(); // `${shotId}:${slot}`
  let destroyed = false;
  const draftPrompts = new Map(); // `${shotId}:${slot}` -> typed prompt override

  container.innerHTML = `<div class="dm-wrap">
    <div class="dm-bar" id="dm-bar"></div>
    <div class="dm-body">
      <aside class="dm-tree" id="dm-tree"></aside>
      <section class="dm-main" id="dm-main"></section>
    </div>
  </div>`;

  const barEl = container.querySelector('#dm-bar');
  const treeEl = container.querySelector('#dm-tree');
  const mainEl = container.querySelector('#dm-main');

  function syncScope() {
    if (selection.kind === 'shot' && selectedBeat) {
      const shot = doc.shots.find(s => s.id === selection.id);
      state.directorScope = { level: 'beat', scene_id: shot?.scene_id || null, shot_id: selection.id, beat_id: selectedBeat.id };
    } else if (selection.kind === 'shot') {
      const shot = doc.shots.find(s => s.id === selection.id);
      state.directorScope = { level: 'shot', scene_id: shot?.scene_id || null, shot_id: selection.id, beat_id: null };
    } else if (selection.kind === 'scene') {
      state.directorScope = { level: 'scene', scene_id: selection.id, shot_id: null, beat_id: null };
    } else {
      state.directorScope = { level: 'project', scene_id: null, shot_id: null, beat_id: null };
    }
    if (selection.kind === 'shot' && state.focus !== selection.id) {
      actions.select(selection.id, { open: false });
    }
    actions.refreshDirector();
  }

  function isEditingMain() {
    const active = document.activeElement;
    return !!(active && mainEl.contains(active) && ['INPUT', 'TEXTAREA', 'SELECT'].includes(active.tagName));
  }

  function refreshValidation(force = false) {
    if (destroyed || !state.pid || (!force && validatedRev === doc.revision)) return;
    if (validationTimer) clearTimeout(validationTimer);
    const delay = force ? 0 : 120;
    validationTimer = setTimeout(async () => {
      validationTimer = null;
      if (destroyed || !state.pid || (!force && validatedRev === doc.revision)) return;
      const targetRev = doc.revision;
      validatedRev = targetRev;
      try {
        const [valRes, refRes] = await Promise.all([
          api.directorValidate(state.pid),
          api.directorReferences(state.pid).catch(() => null),
        ]);
        if (destroyed || targetRev !== doc.revision) return;  // stale or unmounted: drop older response
        const nextSig = JSON.stringify([valRes, refRes?.shots || null]);
        if (nextSig === validationSig) return;  // unchanged: avoid tearing down DOM & image thumbnails
        validationSig = nextSig;
        validation = valRes;
        if (refRes?.shots) {
          refsCache = { rev: targetRev, byShot: new Map(refRes.shots.map(item => [item.shot, item])) };
        }
        renderBar();
        renderTree();
        if (!showAnimatic && !isEditingMain()) renderMain();
      } catch { /* non-fatal */ }
    }, delay);
  }

  function destroyAnimatic() {
    if (animaticKeyHandler) {
      window.removeEventListener('keydown', animaticKeyHandler);
      animaticKeyHandler = null;
    }
    if (animaticSeq) {
      animaticTime = animaticSeq.time || 0;
      animaticSeq.destroy();
      animaticSeq = null;
      animaticSongKey = '';
      animaticSegSig = '';
    }
  }

  function pendingProposals() {
    return (doc.proposals || []).filter(p => p.status === 'pending');
  }

  function shotWarnings(shotId) {
    return [
      ...(validation.timing || []).filter(w => w.shot === shotId),
      ...(validation.continuity || []).filter(w => w.shot === shotId),
      ...(validation.capabilities || []).filter(w => w.shot === shotId),
    ];
  }

  function renderBar() {
    const mode = doc.director?.autonomy || 'collaborative';
    const pending = pendingProposals();
    const warnCount = [...(validation.timing || []), ...(validation.continuity || []), ...(validation.capabilities || [])].filter(w => w.severity === 'warning').length;
    barEl.innerHTML = `
      <div class="dm-bar-group">
        <span class="dm-label">Autonomy</span>
        <div class="seg small">${AUTONOMY.map(([k, lbl]) => `<button data-autonomy="${k}" class="${mode === k ? 'on' : ''}">${lbl}</button>`).join('')}</div>
      </div>
      <div class="dm-bar-group">
        <button class="chip clickable ${showAnimatic ? 'on' : ''}" id="dm-toggle-animatic">${icon('play')}Animatic</button>
        <button class="chip clickable ${showProposals ? 'on' : ''}" id="dm-toggle-proposals">${icon('compare')}Proposals${pending.length ? ` (${pending.length})` : ''}</button>
        <button class="chip clickable ${showPackage ? 'on' : ''}" id="dm-toggle-package">Production Package</button>
        <span class="chip ${warnCount ? 'warn' : ''}" title="Timing, continuity, and read-only backend capability warnings">${icon(warnCount ? 'alert' : 'check')}${warnCount ? `${warnCount} warning${warnCount > 1 ? 's' : ''}` : 'Checks clean'}</span>
      </div>`;
    barEl.querySelectorAll('[data-autonomy]').forEach(btn => btn.onclick = async () => {
      await actions.ops([{ op: 'director_autonomy', autonomy: btn.dataset.autonomy }]);
    });
    barEl.querySelector('#dm-toggle-package').onclick = async () => {
      showPackage = !showPackage;
      if (showPackage) { showProposals = false; showAnimatic = false; destroyAnimatic(); }
      else packagePreview = null;
      renderBar();
      renderMain();
      if (showPackage) await loadPackage(true);
    };
    barEl.querySelector('#dm-toggle-animatic').onclick = () => {
      showPackage = false;
      packagePreview = null;
      showAnimatic = !showAnimatic;
      if (showAnimatic) showProposals = false;
      else destroyAnimatic();
      renderBar();
      renderMain();
    };
    barEl.querySelector('#dm-toggle-proposals').onclick = () => {
      showPackage = false;
      packagePreview = null;
      showProposals = !showProposals;
      if (showProposals) { showAnimatic = false; destroyAnimatic(); }
      renderBar();
      renderMain();
    };
  }

  function renderTree() {
    const bible = doc.bible || { environments: [], props: [], continuity_rules: [] };
    const scenes = doc.scenes || [];
    const unassigned = (doc.shots || []).filter(s => !s.scene_id || !scenes.some(sc => sc.id === s.scene_id));
    const treeItem = (kind, id, label, extra = '', active = selection.kind === kind && selection.id === id) =>
      `<button class="dm-node ${active ? 'on' : ''}" data-sel-kind="${kind}" data-sel-id="${esc(id)}"><span class="dm-node-lbl">${label}</span>${extra}</button>`;

    const shotBadge = shot => {
      const w = shotWarnings(shot.id).filter(x => x.severity === 'warning').length;
      return `<span class="dm-badges">${shot.approved ? icon('check', 'ok') : ''}${shot.locked ? icon('lock', 'lk') : ''}${w ? `<span class="dm-dot warn" title="${w} warnings">${w}</span>` : ''}<span class="mono">${formatDuration(shot.duration_s)}</span></span>`;
    };

    treeEl.innerHTML = `
      <div class="dm-section">
        <div class="dm-sec-head"><span>Production Bible</span></div>
        ${treeItem('bible', 'environments', `${icon('image')}Environments`, `<span class="mono">${(bible.environments || []).length}</span>`)}
        ${treeItem('bible', 'props', `${icon('layers')}Props`, `<span class="mono">${(bible.props || []).length}</span>`)}
        ${treeItem('bible', 'continuity_rules', `${icon('target')}Continuity rules`, `<span class="mono">${(bible.continuity_rules || []).length}</span>`)}
      </div>
      <div class="dm-section">
        <div class="dm-sec-head"><span>Scenes &amp; Shots</span><button class="btn tiny" id="dm-add-scene" title="Add scene">${icon('plus')}Scene</button></div>
        ${scenes.map(sc => {
          const scShots = (doc.shots || []).filter(s => s.scene_id === sc.id);
          return `<div class="dm-scene-group">
            ${treeItem('scene', sc.id, `${icon('film')}${esc(sc.title || sc.id)}`, `<span class="dm-badges">${sc.approved ? icon('check', 'ok') : ''}${sc.locked ? icon('lock', 'lk') : ''}<span class="mono">${scShots.length}</span></span>`)}
            <div class="dm-indent">${scShots.map(s => treeItem('shot', s.id, `${esc(s.title || s.id)}`, shotBadge(s))).join('')}</div>
          </div>`;
        }).join('')}
        ${unassigned.length ? `<div class="dm-scene-group"><div class="dm-subhead">Unassigned shots</div>
          <div class="dm-indent">${unassigned.map(s => treeItem('shot', s.id, `${esc(s.title || s.id)}`, shotBadge(s))).join('')}</div></div>` : ''}
      </div>`;

    treeEl.querySelectorAll('[data-sel-kind]').forEach(btn => btn.onclick = () => {
      selection = { kind: btn.dataset.selKind, id: btn.dataset.selId };
      showPackage = false;
      packagePreview = null;
      promptPreview = null;
      selectedBeat = null;
      showProposals = false;
      if (showAnimatic) { showAnimatic = false; destroyAnimatic(); }
      syncScope();
      renderBar();
      renderTree();
      renderMain();
    });
    treeEl.querySelector('#dm-add-scene').onclick = async () => {
      const res = await actions.ops([{ op: 'scene_upsert', scene: { title: `Scene ${(doc.scenes || []).length + 1}` } }]);
      const id = res?.[0]?.id;
      if (id) { selection = { kind: 'scene', id }; syncScope(); renderTree(); renderMain(); }
    };
  }

  function renderProposals() {
    const pending = pendingProposals();
    if (!pending.length) return `<div class="dm-card"><h3>Staged Proposals</h3><p class="muted">No pending proposals. In Supervised mode, or when AI proposes edits to approved material, before-and-after diffs appear here for approval.</p></div>`;
    return `<div class="dm-card"><h3>Staged Proposals (${pending.length})</h3>
      ${pending.map(p => `<div class="dm-proposal">
        <div class="dm-prop-head">
          <div><strong>${esc(p.summary || p.id)}</strong> <span class="chip">${esc(p.category || 'edit')}</span> <span class="mono muted">${esc(p.id)}</span></div>
          <div class="dm-bar-group">
            <button class="btn small primary" data-accept-prop="${esc(p.id)}">${icon('check')}Accept</button>
            <button class="btn small" data-reject-prop="${esc(p.id)}">${icon('x')}Reject</button>
          </div>
        </div>
        <div class="dm-diffs">${(p.diffs || []).map(d => `<div class="dm-diff-row">
          <span class="mono dm-diff-path">${esc(d.path)}</span>
          <span class="dm-diff-before">${esc(fmtVal(d.before))}</span>
          <span class="muted">→</span>
          <span class="dm-diff-after">${esc(fmtVal(d.after))}</span>
        </div>`).join('') || '<div class="muted">No field changes</div>'}</div>
      </div>`).join('')}
    </div>`;
  }

  function renderBibleDomain(domain) {
    const items = (doc.bible || {})[domain] || [];
    const titles = { environments: 'Environments', props: 'Props & Objects', continuity_rules: 'Continuity Rules' };
    mainEl.innerHTML = `<div class="dm-card">
      <div class="dm-card-head"><h3>${titles[domain]}</h3><button class="btn small primary" id="dm-bible-add">${icon('plus')}Add</button></div>
      <div class="dm-list">${items.length ? items.map(item => `<div class="dm-row" data-bid="${esc(item.id)}">
        <div class="dm-row-head">
          <span class="mono muted">${esc(item.id)}</span>
          <div class="dm-bar-group">
            <button class="btn tiny ${item.approved ? 'primary' : ''}" data-b-approve="${esc(item.id)}">${icon('check')}${item.approved ? 'Approved' : 'Approve'}</button>
            <button class="btn tiny ${item.locked ? 'on' : ''}" data-b-lock="${esc(item.id)}">${icon(item.locked ? 'lock' : 'unlock')}${item.locked ? 'Locked' : 'Lock'}</button>
            <button class="btn tiny danger" data-b-del="${esc(item.id)}">${icon('trash')}</button>
          </div>
        </div>
        <div class="dm-grid">
          ${domain === 'environments' ? `
            <label>Name<input data-bf="name" value="${esc(item.name)}"></label>
            <label>Lighting<input data-bf="lighting" value="${esc(item.lighting)}"></label>
            <label>Weather<input data-bf="weather" value="${esc(item.weather)}"></label>
            <label>Time of day<input data-bf="time_of_day" value="${esc(item.time_of_day)}"></label>
            <label class="span2">Description / Layout<textarea data-bf="description" rows="2">${esc(item.description)}</textarea></label>`
          : domain === 'props' ? `
            <label>Name<input data-bf="name" value="${esc(item.name)}"></label>
            <label>Owner (cast id)<input data-bf="owner_cast_id" value="${esc(item.owner_cast_id || '')}"></label>
            <label>Placement<input data-bf="placement" value="${esc(item.placement)}"></label>
            <label>State<input data-bf="state" value="${esc(item.state)}"></label>
            <label class="span2">Description<textarea data-bf="description" rows="2">${esc(item.description)}</textarea></label>`
          : `
            <label>Subject id (cast/env)<input data-bf="subject_id" value="${esc(item.subject_id || '')}"></label>
            <label>Field (e.g. wardrobe)<input data-bf="field" value="${esc(item.field)}"></label>
            <label>Expected value<input data-bf="expected_value" value="${esc(item.expected_value ?? '')}"></label>
            <label class="span2">Rule description<input data-bf="rule" value="${esc(item.rule)}"></label>`}
        </div>
      </div>`).join('') : '<p class="muted">No entries yet. Click Add or ask the AI Director to populate the Production Bible.</p>'}</div>
    </div>`;

    mainEl.querySelector('#dm-bible-add').onclick = async () => {
      const defaults = domain === 'environments' ? { name: 'New environment' } : domain === 'props' ? { name: 'New prop' } : { rule: 'Keep wardrobe consistent', field: 'wardrobe' };
      await actions.ops([{ op: 'bible_upsert', domain, item: defaults }]);
    };
    mainEl.querySelectorAll('[data-b-approve]').forEach(btn => btn.onclick = async () => {
      const cur = items.find(x => x.id === btn.dataset.bApprove);
      await actions.ops([{ op: 'bible_upsert', domain, id: cur.id, item: { approved: !cur.approved } }]);
    });
    mainEl.querySelectorAll('[data-b-lock]').forEach(btn => btn.onclick = async () => {
      const cur = items.find(x => x.id === btn.dataset.bLock);
      await actions.ops([{ op: 'bible_upsert', domain, id: cur.id, item: { locked: !cur.locked } }]);
    });
    mainEl.querySelectorAll('[data-b-del]').forEach(btn => btn.onclick = async () => {
      if (await confirmDialog({ title: 'Delete bible item?', text: `Remove ${btn.dataset.bDel}?`, ok: 'Delete' })) {
        await actions.ops([{ op: 'bible_remove', domain, id: btn.dataset.bDel }]);
      }
    });
    mainEl.querySelectorAll('.dm-row').forEach(row => {
      row.querySelectorAll('[data-bf]').forEach(input => input.onchange = async () => {
        const val = input.value.trim();
        await actions.ops([{ op: 'bible_upsert', domain, id: row.dataset.bid, item: { [input.dataset.bf]: val || null } }]);
      });
    });
  }

  function renderScene(scene) {
    const envs = (doc.bible || {}).environments || [];
    const scShots = (doc.shots || []).filter(s => s.scene_id === scene.id);
    mainEl.innerHTML = `<div class="dm-card">
      <div class="dm-card-head">
        <h3>${esc(scene.title || scene.id)} <span class="mono muted">${esc(scene.id)}</span></h3>
        <div class="dm-bar-group">
          <button class="btn small ${scene.approved ? 'primary' : ''}" id="dm-sc-approve">${icon('check')}${scene.approved ? 'Approved' : 'Approve'}</button>
          <button class="btn small ${scene.locked ? 'on' : ''}" id="dm-sc-lock">${icon(scene.locked ? 'lock' : 'unlock')}${scene.locked ? 'Locked' : 'Lock'}</button>
          <button class="btn small danger" id="dm-sc-del">${icon('trash')}</button>
        </div>
      </div>
      <div class="dm-grid">
        <label>Title<input data-sf="title" value="${esc(scene.title)}"></label>
        <label>Environment<select data-sf="environment_id"><option value="">—</option>${envs.map(e => `<option value="${esc(e.id)}" ${scene.environment_id === e.id ? 'selected' : ''}>${esc(e.name || e.id)}</option>`).join('')}</select></label>
        <label>Lighting<input data-sf="lighting" value="${esc(scene.lighting)}"></label>
        <label>Weather<input data-sf="weather" value="${esc(scene.weather)}"></label>
        <label>Time of day<input data-sf="time_of_day" value="${esc(scene.time_of_day)}"></label>
        <label class="span2">Summary<textarea data-sf="summary" rows="2">${esc(scene.summary)}</textarea></label>
      </div>
      <h4>Shots in this scene (${scShots.length})</h4>
      <div class="dm-chips">${scShots.map(s => `<button class="chip clickable" data-open-shot="${esc(s.id)}">${esc(s.title || s.id)} · ${formatDuration(s.duration_s)}</button>`).join('') || '<span class="muted">No shots assigned yet.</span>'}</div>
    </div>`;
    mainEl.querySelector('#dm-sc-approve').onclick = () => actions.ops([{ op: 'scene_upsert', id: scene.id, scene: { approved: !scene.approved } }]);
    mainEl.querySelector('#dm-sc-lock').onclick = () => actions.ops([{ op: 'scene_upsert', id: scene.id, scene: { locked: !scene.locked } }]);
    mainEl.querySelector('#dm-sc-del').onclick = async () => {
      if (await confirmDialog({ title: 'Delete scene?', text: 'Shots stay in the production as unassigned.', ok: 'Delete' })) {
        await actions.ops([{ op: 'scene_remove', id: scene.id }]);
        selection = { kind: 'bible', id: 'environments' };
        syncScope();
      }
    };
    mainEl.querySelectorAll('[data-sf]').forEach(el => el.onchange = () => actions.ops([{ op: 'scene_upsert', id: scene.id, scene: { [el.dataset.sf]: el.value || null } }]));
    mainEl.querySelectorAll('[data-open-shot]').forEach(btn => btn.onclick = () => { selection = { kind: 'shot', id: btn.dataset.openShot }; selectedBeat = null; syncScope(); renderTree(); renderMain(); });
  }

  function renderShot(shot) {
    const duration = Math.max(0.5, Number(shot.duration_s) || 5.0);
    const scenes = doc.scenes || [];
    const warnings = shotWarnings(shot.id);
    const beatObj = selectedBeat ? (shot[selectedBeat.track] || []).find(b => b.id === selectedBeat.id) : null;
    if (selectedBeat && !beatObj) selectedBeat = null;

    mainEl.innerHTML = `<div class="dm-card">
      <div class="dm-card-head">
        <div><h3>${esc(shot.title || shot.id)} <span class="mono muted">${esc(shot.id)} · ${formatDuration(duration)}</span></h3></div>
        <div class="dm-bar-group">
          <select id="dm-shot-scene" title="Scene"><option value="">No scene</option>${scenes.map(sc => `<option value="${esc(sc.id)}" ${shot.scene_id === sc.id ? 'selected' : ''}>${esc(sc.title || sc.id)}</option>`).join('')}</select>
          <select id="dm-shot-cont" title="Continuity mode">${CONT_MODES.map(([k, lbl]) => `<option value="${k}" ${(shot.continuity_mode || 'continuous') === k ? 'selected' : ''}>${lbl}</option>`).join('')}</select>
          <button class="btn small ${shot.approved ? 'primary' : ''}" id="dm-shot-approve">${icon('check')}${shot.approved ? 'Approved' : 'Approve'}</button>
          <button class="btn small ${shot.locked ? 'on' : ''}" id="dm-shot-lock">${icon(shot.locked ? 'lock' : 'unlock')}${shot.locked ? 'Locked' : 'Lock'}</button>
        </div>
      </div>

      ${warnings.length ? `<div class="dm-warnings">${warnings.map(w => `<div class="dm-warn ${w.severity}">${icon(w.severity === 'warning' ? 'alert' : 'info')}<span>${esc(w.message)}${w.suggestion ? ` <em>${esc(w.suggestion)}</em>` : ''}</span></div>`).join('')}</div>` : ''}

      <div class="dm-tracks">
        <div class="dm-ruler"><span>0s</span><span>${(duration / 2).toFixed(1)}s</span><span>${duration.toFixed(1)}s</span></div>
        ${TRACKS.map(([tk, label, cls]) => {
          const items = shot[tk] || [];
          return `<div class="dm-track-row">
            <div class="dm-track-lbl"><span>${label}</span><button class="btn tiny" data-add-beat="${tk}" title="Add ${label} beat">${icon('plus')}</button></div>
            <div class="dm-lane">${items.map(b => {
              const left = Math.max(0, Math.min(100, (Number(b.start_s) / duration) * 100));
              const width = Math.max(4, Math.min(100 - left, ((Number(b.end_s) - Number(b.start_s)) / duration) * 100));
              const text = tk === 'actions' ? (b.action || b.id) : tk === 'camera_track' ? (`${b.framing || ''} ${b.movement || ''}`.trim() || b.id) : tk === 'expression_track' ? (b.expression || b.id) : (b.text || b.kind || b.id);
              const active = selectedBeat?.track === tk && selectedBeat?.id === b.id;
              return `<button class="dm-beat ${cls} ${active ? 'on' : ''}" style="left:${left}%;width:${width}%" data-beat-track="${tk}" data-beat-id="${esc(b.id)}" title="${esc(text)} (${b.start_s}s–${b.end_s}s)">
                <span class="dm-beat-txt">${esc(text)}</span>${b.repetition && tk === 'actions' ? `<span class="dm-tag">${esc(b.repetition)}</span>` : ''}${b.locked ? icon('lock', 'lk') : ''}
              </button>`;
            }).join('')}</div>
          </div>`;
        }).join('')}
      </div>

      ${beatObj ? `<div class="dm-beat-editor">
        <div class="dm-card-head">
          <h4>Selected ${esc(selectedBeat.track)} · <span class="mono">${esc(beatObj.id)}</span></h4>
          <div class="dm-bar-group">
            <button class="btn tiny ${beatObj.approved ? 'primary' : ''}" id="dm-beat-approve">${icon('check')}${beatObj.approved ? 'Approved' : 'Approve'}</button>
            <button class="btn tiny ${beatObj.locked ? 'on' : ''}" id="dm-beat-lock">${icon(beatObj.locked ? 'lock' : 'unlock')}${beatObj.locked ? 'Locked' : 'Lock'}</button>
            <button class="btn tiny danger" id="dm-beat-del">${icon('trash')}</button>
          </div>
        </div>
        <div class="dm-grid">
          <label>Start (s)<input type="number" step="0.1" id="be-start" value="${beatObj.start_s}"></label>
          <label>End (s)<input type="number" step="0.1" id="be-end" value="${beatObj.end_s}"></label>
          ${selectedBeat.track === 'actions' ? `
            <label>Subject (cast id)<input id="be-subject" value="${esc(beatObj.subject || '')}"></label>
            <label>Repetition<select id="be-rep">${REPETITIONS.map(r => `<option value="${r}" ${beatObj.repetition === r ? 'selected' : ''}>${r}</option>`).join('')}</select></label>
            <label>Action<input id="be-action" value="${esc(beatObj.action || '')}"></label>
            <label>Target pose<input id="be-pose" value="${esc(beatObj.target_pose || '')}"></label>`
          : selectedBeat.track === 'camera_track' ? `
            <label>Framing<input id="be-framing" value="${esc(beatObj.framing || '')}"></label>
            <label>Movement<input id="be-movement" value="${esc(beatObj.movement || '')}"></label>`
          : selectedBeat.track === 'expression_track' ? `
            <label>Subject (cast id)<input id="be-subject" value="${esc(beatObj.subject || '')}"></label>
            <label>Expression<input id="be-expr" value="${esc(beatObj.expression || '')}"></label>`
          : `
            <label>Kind<select id="be-kind">${AUDIO_KINDS.map(k => `<option value="${k}" ${beatObj.kind === k ? 'selected' : ''}>${k}</option>`).join('')}</select></label>
            <label>Cue / Lyric<input id="be-text" value="${esc(beatObj.text || '')}"></label>`}
        </div>
        <div class="dm-bar-group"><button class="btn small primary" id="dm-beat-save">Save beat</button></div>
      </div>` : '<p class="muted">Click any beat on a track to edit it or scope the AI Director chat to that beat.</p>'}

      <details class="dm-continuity">
        <summary>Continuity State (Start / End) &amp; Clip Plan</summary>
        <div class="dm-grid">
          <label>Start state JSON<textarea id="dm-start-state" rows="3" class="mono">${esc(JSON.stringify(shot.start_state || {}, null, 2))}</textarea></label>
          <label>End state JSON<textarea id="dm-end-state" rows="3" class="mono">${esc(JSON.stringify(shot.end_state || {}, null, 2))}</textarea></label>
        </div>
        <button class="btn small" id="dm-save-states">Save states</button>
      </details>

      ${renderPrevisSection(shot)}
    </div>`;

    bindPrevisHandlers(shot);
    mainEl.insertAdjacentHTML('beforeend', promptSection(shot));
    bindPromptActions(shot);

    mainEl.querySelector('#dm-shot-scene').onchange = e => actions.ops([{ op: 'shot_tracks', shot: shot.id, scene_id: e.target.value || null }]);
    mainEl.querySelector('#dm-shot-cont').onchange = e => actions.ops([{ op: 'shot_tracks', shot: shot.id, continuity_mode: e.target.value }]);
    mainEl.querySelector('#dm-shot-approve').onclick = () => actions.ops([{ op: 'shot_tracks', shot: shot.id, approved: !shot.approved }]);
    mainEl.querySelector('#dm-shot-lock').onclick = () => actions.ops([{ op: 'update_shot', shot: shot.id, fields: { locked: !shot.locked } }]);

    mainEl.querySelectorAll('[data-add-beat]').forEach(btn => btn.onclick = async () => {
      const tk = btn.dataset.addBeat;
      const list = structuredClone(shot[tk] || []);
      const lastEnd = list.reduce((m, b) => Math.max(m, Number(b.end_s) || 0), 0);
      const start = Math.min(Math.max(0, lastEnd), Math.max(0, duration - 0.5));
      const end = Math.min(duration, +(start + Math.min(2.0, duration - start)).toFixed(2));
      const base = tk === 'actions' ? { start_s: start, end_s: end, action: 'new_action', repetition: 'once' }
        : tk === 'camera_track' ? { start_s: start, end_s: end, framing: 'medium', movement: 'static' }
        : tk === 'expression_track' ? { start_s: start, end_s: end, expression: 'neutral' }
        : { start_s: start, end_s: end, kind: 'music', text: '' };
      list.push(base);
      await actions.ops([{ op: 'shot_tracks', shot: shot.id, [tk]: list }]);
    });

    mainEl.querySelectorAll('[data-beat-id]').forEach(btn => btn.onclick = () => {
      selectedBeat = { track: btn.dataset.beatTrack, id: btn.dataset.beatId };
      syncScope();
      renderMain();
    });

    if (beatObj) {
      const updateList = fn => {
        const list = structuredClone(shot[selectedBeat.track] || []);
        const idx = list.findIndex(b => b.id === beatObj.id);
        if (idx < 0) return null;
        fn(list, idx);
        return actions.ops([{ op: 'shot_tracks', shot: shot.id, [selectedBeat.track]: list }]);
      };
      mainEl.querySelector('#dm-beat-approve').onclick = () => updateList((l, i) => { l[i].approved = !l[i].approved; });
      mainEl.querySelector('#dm-beat-lock').onclick = () => updateList((l, i) => { l[i].locked = !l[i].locked; });
      mainEl.querySelector('#dm-beat-del').onclick = async () => {
        await updateList((l, i) => { l.splice(i, 1); });
        selectedBeat = null;
        syncScope();
      };
      mainEl.querySelector('#dm-beat-save').onclick = () => updateList((l, i) => {
        l[i].start_s = Number(mainEl.querySelector('#be-start').value);
        l[i].end_s = Number(mainEl.querySelector('#be-end').value);
        if (selectedBeat.track === 'actions') {
          l[i].subject = mainEl.querySelector('#be-subject').value.trim();
          l[i].repetition = mainEl.querySelector('#be-rep').value;
          l[i].action = mainEl.querySelector('#be-action').value.trim();
          l[i].target_pose = mainEl.querySelector('#be-pose').value.trim();
        } else if (selectedBeat.track === 'camera_track') {
          l[i].framing = mainEl.querySelector('#be-framing').value.trim();
          l[i].movement = mainEl.querySelector('#be-movement').value.trim();
        } else if (selectedBeat.track === 'expression_track') {
          l[i].subject = mainEl.querySelector('#be-subject').value.trim();
          l[i].expression = mainEl.querySelector('#be-expr').value.trim();
        } else {
          l[i].kind = mainEl.querySelector('#be-kind').value;
          l[i].text = mainEl.querySelector('#be-text').value.trim();
        }
      });
    }

    mainEl.querySelector('#dm-save-states').onclick = async () => {
      try {
        const start_state = JSON.parse(mainEl.querySelector('#dm-start-state').value || '{}');
        const end_state = JSON.parse(mainEl.querySelector('#dm-end-state').value || '{}');
        await actions.ops([{ op: 'shot_tracks', shot: shot.id, start_state, end_state }]);
      } catch (err) { toast(`Invalid state JSON: ${err.message}`, 'error', 5000); }
    };
  }

  function renderPrevisSection(shot) {
    const previs = shot.previs || {};
    const rec = refsCache.byShot.get(shot.id);
    const strategies = rec?.strategies || [];
    const reusable = rec?.reusable_assets || [];
    const missing = rec?.missing_assets || [];
    const recSlots = new Set(rec?.recommended_slots || ['storyboard']);
    return `<div class="dm-previs">
      <div class="dm-card-head">
        <h4>Visual Pre-Production &amp; Reference Strategy</h4>
        <span class="muted" style="font-size:12px">Separate from takes &amp; render settings until promoted</span>
      </div>
      ${rec ? `<div class="dm-ref-advisor">
        <div class="dm-chips">
          ${strategies.map(s => `<span class="chip ${s.priority === 'high' ? 'warn' : ''}" title="${esc(s.message)}">${icon(s.priority === 'high' ? 'alert' : 'info')}${esc(s.situation.replace(/_/g, ' '))}</span>`).join('')}
        </div>
        ${reusable.length ? `<div class="dm-ref-row"><span class="muted">Reuse:</span> ${reusable.map(a => `<span class="chip" title="${esc(a.path || '')}">${a.pinned ? 'Pinned' : esc(a.kind)}: ${esc(a.name)}</span>`).join('')}</div>` : ''}
        ${missing.length ? `<div class="dm-ref-row"><span class="muted">Missing:</span> ${missing.map(a => `<span class="chip warn" title="${esc(a.reason || '')}">${esc(a.kind)}: ${esc(a.name)}</span>`).join('')}</div>` : ''}
      </div>` : ''}
      <div class="dm-previs-grid">
        ${PREVIS_SLOTS.map(([slot, label, hint]) => {
          const item = previs[slot];
          const key = `${shot.id}:${slot}`;
          const busy = busyPrevis.has(key);
          const isKeyframe = slot === 'start_keyframe' || slot === 'end_keyframe';
          const shotIdx = (doc.shots || []).findIndex(s => s.id === shot.id);
          const hasPrevShot = shotIdx > 0 && (doc.shots || []).slice(0, shotIdx).some(s => s.included !== false);
          const canGrabPrev = slot === 'start_keyframe' && (hasPrevShot || !!shot.start_from?.shot);
          const hasStartKf = !!previs.start_keyframe?.path;
          const hasEndKf = !!previs.end_keyframe?.path;
          const promptHint = slot === 'end_keyframe' && hasStartKf
            ? 'Optional prompt override (in-place edit from Start Keyframe)'
            : slot === 'storyboard' && (hasStartKf || hasEndKf)
              ? `Optional prompt override (in-place edit from ${hasStartKf ? 'Start Keyframe' : 'End Keyframe'})`
              : 'Optional prompt override (auto-built from shot if blank)';
          const tierLabel = slot === 'storyboard'
            ? (doc.brief?.draft_resolution ? `Draft · ${doc.brief.draft_resolution}` : (doc.brief?.resolution || 'Draft'))
            : `Final · ${doc.brief?.resolution || 'Full'}`;
          const genLabel = item?.path
            ? 'Regenerate'
            : slot === 'end_keyframe'
              ? 'Generate final frame'
              : slot === 'start_keyframe'
                ? 'Generate start frame'
                : 'Generate';
          const promotedPath = slot === 'start_keyframe' ? shot.generation?.settings?.image_start : slot === 'end_keyframe' ? shot.generation?.settings?.image_end : null;
          const isPromoted = !!(item?.path && (Array.isArray(promotedPath) ? promotedPath.includes(item.path) : promotedPath === item.path));
          return `<div class="dm-previs-card ${recSlots.has(slot) ? 'recommended' : ''}" data-previs-slot="${slot}">
            <div class="dm-row-head">
              <strong>${label}</strong>
              <span class="dm-badges">
                <span class="dm-tag" title="${slot === 'storyboard' ? 'Draft-tier storyboard image' : 'Full final-resolution keyframe image'}">${esc(tierLabel)}</span>
                ${recSlots.has(slot) ? '<span class="dm-tag">Recommended</span>' : ''}
                ${item?.approved ? icon('check', 'ok') : ''}
                ${item?.locked ? icon('lock', 'lk') : ''}
              </span>
            </div>
            <div class="dm-previs-thumb">
              ${item?.path ? `<img src="${actions.file(item.path)}" alt="${esc(label)}" loading="lazy" decoding="async">` : `<span class="muted">${esc(hint)}</span>`}
            </div>
            <input class="dm-previs-prompt" data-pv-prompt="${slot}" placeholder="${esc(promptHint)}" value="${esc(draftPrompts.has(key) ? draftPrompts.get(key) : (item?.prompt || ''))}">
            <div class="dm-bar-group">
              <button class="btn tiny primary" data-pv-gen="${slot}" ${busy || item?.locked ? 'disabled' : ''}>${busy ? '<span class="spinner"></span>' : icon('wand')}${genLabel}</button>
              ${canGrabPrev ? `<button class="btn tiny" data-pv-prev="${slot}" ${busy || item?.locked ? 'disabled' : ''} title="Grab the exact last frame from the previous shot's take (or end keyframe) on CPU — zero GPU">${icon('copy')}From prev shot</button>` : ''}
              <button class="btn tiny" data-pv-upload="${slot}" ${busy || item?.locked ? 'disabled' : ''}>${icon('upload')}Upload</button>
              ${item?.path ? `
                <button class="btn tiny ${item.approved ? 'primary' : ''}" data-pv-approve="${slot}">${icon('check')}${item.approved ? 'Approved' : 'Approve'}</button>
                <button class="btn tiny ${item.locked ? 'on' : ''}" data-pv-lock="${slot}">${icon(item.locked ? 'lock' : 'unlock')}</button>
                <button class="btn tiny danger" data-pv-clear="${slot}" ${item.locked ? 'disabled' : ''}>${icon('trash')}</button>` : ''}
            </div>
            ${isKeyframe && item?.path ? `<button class="btn tiny ${isPromoted ? 'on' : ''}" data-pv-promote="${slot}" title="Explicitly copy this keyframe into shot generation settings">${icon('sparkles')}${isPromoted ? `Promoted to ${slot === 'start_keyframe' ? 'Start' : 'End'} frame` : `Promote → ${slot === 'start_keyframe' ? 'Start' : 'End'} frame`}</button>` : ''}
          </div>`;
        }).join('')}
      </div>
    </div>`;
  }

  function bindPrevisHandlers(shot) {
    mainEl.querySelectorAll('[data-pv-prompt]').forEach(input => {
      input.oninput = () => draftPrompts.set(`${shot.id}:${input.dataset.pvPrompt}`, input.value);
    });
    const promptFor = slot => {
      const key = `${shot.id}:${slot}`;
      const el = mainEl.querySelector(`[data-pv-prompt="${slot}"]`);
      return (el ? el.value : (draftPrompts.get(key) ?? shot.previs?.[slot]?.prompt ?? '')).trim();
    };
    mainEl.querySelectorAll('[data-pv-gen]').forEach(btn => btn.onclick = async () => {
      const slot = btn.dataset.pvGen;
      const key = `${shot.id}:${slot}`;
      const typedPrompt = promptFor(slot);
      busyPrevis.add(key);
      renderMain();
      let applied = false;
      try {
        const tier = slot === 'storyboard' ? 'rough' : 'refined';
        const res = await api.generatePrevis(state.pid, shot.id, slot, typedPrompt, tier);
        busyPrevis.delete(key);
        draftPrompts.delete(key);
        if (!destroyed && res?.doc) { doc = res.doc; actions.applyDoc(res.doc); applied = true; }
        toast(`Generated ${slot.replace('_', ' ')} for ${shot.id}.`, 'ok');
      } catch (err) { toast(err.message, 'error', 6000); }
      finally {
        busyPrevis.delete(key);
        if (!destroyed) {
          if (!applied) { renderBar(); renderTree(); renderMain(); }
          refreshValidation(true);
        }
      }
    });
    mainEl.querySelectorAll('[data-pv-prev]').forEach(btn => btn.onclick = async () => {
      const slot = btn.dataset.pvPrev;
      const key = `${shot.id}:${slot}`;
      busyPrevis.add(key);
      renderMain();
      let applied = false;
      try {
        const res = await api.previsFromShot(state.pid, shot.id, slot);
        busyPrevis.delete(key);
        draftPrompts.delete(key);
        if (!destroyed && res?.doc) { doc = res.doc; actions.applyDoc(res.doc); applied = true; }
        toast(`Grabbed ${res?.at === 'start' ? 'first' : 'last'} frame from ${res?.source_shot || 'previous shot'}.`, 'ok');
      } catch (err) { toast(err.message, 'error', 6000); }
      finally {
        busyPrevis.delete(key);
        if (!destroyed) {
          if (!applied) { renderBar(); renderTree(); renderMain(); }
          refreshValidation(true);
        }
      }
    });
    mainEl.querySelectorAll('[data-pv-upload]').forEach(btn => btn.onclick = async () => {
      const slot = btn.dataset.pvUpload;
      const key = `${shot.id}:${slot}`;
      const typedPrompt = promptFor(slot);
      const files = await pickFiles(IMAGE_ACCEPT, false);
      if (!files.length) return;
      busyPrevis.add(key);
      renderMain();
      let applied = false;
      try {
        const res = await api.uploadPrevis(state.pid, shot.id, files[0], slot, typedPrompt);
        busyPrevis.delete(key);
        draftPrompts.delete(key);
        if (!destroyed && res?.doc) { doc = res.doc; actions.applyDoc(res.doc); applied = true; }
        toast(`Uploaded ${slot.replace('_', ' ')} for ${shot.id}.`, 'ok');
      } catch (err) { toast(err.message, 'error', 6000); }
      finally {
        busyPrevis.delete(key);
        if (!destroyed) {
          if (!applied) { renderBar(); renderTree(); renderMain(); }
          refreshValidation(true);
        }
      }
    });
    mainEl.querySelectorAll('[data-pv-approve]').forEach(btn => btn.onclick = () => {
      const slot = btn.dataset.pvApprove;
      const cur = shot.previs?.[slot];
      if (!cur) return;
      actions.ops([{ op: 'shot_previs', shot: shot.id, slot, approved: !cur.approved }]);
    });
    mainEl.querySelectorAll('[data-pv-lock]').forEach(btn => btn.onclick = () => {
      const slot = btn.dataset.pvLock;
      const cur = shot.previs?.[slot];
      if (!cur) return;
      actions.ops([{ op: 'shot_previs', shot: shot.id, slot, locked: !cur.locked }]);
    });
    mainEl.querySelectorAll('[data-pv-clear]').forEach(btn => btn.onclick = async () => {
      const slot = btn.dataset.pvClear;
      if (await confirmDialog({ title: 'Clear previs image?', text: `Remove ${slot.replace('_', ' ')} from ${shot.id}?`, ok: 'Clear' })) {
        await actions.ops([{ op: 'shot_previs', shot: shot.id, slot, clear: true }]);
      }
    });
    mainEl.querySelectorAll('[data-pv-promote]').forEach(btn => btn.onclick = async () => {
      const slot = btn.dataset.pvPromote;
      try {
        const res = await api.promotePrevis(state.pid, shot.id, slot, false);
        if (!destroyed && res?.doc) { doc = res.doc; actions.applyDoc(res.doc); }
        else if (!destroyed) renderMain();
        toast(`Promoted ${slot.replace('_', ' ')} to ${slot === 'start_keyframe' ? 'image_start' : 'image_end'}.`, 'ok');
      } catch (err) {
        if (err.status === 409 && /replace=true/i.test(err.message)) {
          if (await confirmDialog({ title: 'Replace existing shot anchor?', text: err.message, ok: 'Replace' })) {
            try {
              const res = await api.promotePrevis(state.pid, shot.id, slot, true);
              if (!destroyed && res?.doc) { doc = res.doc; actions.applyDoc(res.doc); }
              else if (!destroyed) renderMain();
              toast(`Promoted ${slot.replace('_', ' ')} to ${slot === 'start_keyframe' ? 'image_start' : 'image_end'}.`, 'ok');
            } catch (err2) { toast(err2.message, 'error', 6000); }
          }
          return;
        }
        toast(err.message, 'error', 6000);
      }
    });
  }

  function renderAnimatic() {
    const segs = segments(doc, actions.take);
    const total = segs.length ? Math.max(...segs.map(s => s.start + s.duration)) : 0;
    const hasTakes = segs.some(s => !!s.take);
    const includeTakes = animaticIncludeTakes !== null ? animaticIncludeTakes : hasTakes;
    const animaticOnly = !includeTakes;
    const songKey = `${doc.brief.song || ''}|${doc.edit?.audio_mode || 'song'}|${doc.edit?.song_start_s || 0}`;
    const segSig = JSON.stringify([
      animaticOnly,
      segs.map(s => [s.shot.id, s.shot.scene_id, s.start, s.duration, s.transition?.type, s.transition?.duration, s.shot.title, s.shot.intent, s.shot.camera,
        s.take?.id, s.take?.path, s.take?.poster,
        s.shot.generation?.settings?.image_start, s.shot.start_state,
        s.shot.previs?.storyboard?.path, s.shot.previs?.start_keyframe?.path, s.shot.previs?.end_keyframe?.path,
        s.shot.actions, s.shot.camera_track, s.shot.expression_track, s.shot.audio_track]),
      doc.bible?.environments, doc.cast?.map(c => [c.id, c.name]), doc.edit?.audio_tracks,
    ]);
    if (!mainEl.querySelector('#dm-anim-stage') || animaticSongKey !== songKey) {
      destroyAnimatic();
      mainEl.innerHTML = `<div class="dm-card dm-animatic">
        <div class="dm-card-head">
          <h3>Animatic <span class="mono muted" id="dm-anim-meta">${segs.length} shots · ${formatDuration(total)}</span></h3>
          <div class="dm-bar-group">
            <div class="seg small" id="dm-anim-source" title="Switch between Previs/blocking frames only or include rendered takes">
              <button data-anim-mode="previs" class="${animaticOnly ? 'on' : ''}">Previs only</button>
              <button data-anim-mode="takes" class="${!animaticOnly ? 'on' : ''}">With takes</button>
            </div>
          </div>
        </div>
        <div class="dm-anim-stage" id="dm-anim-stage" title="Click or press Space to Play / Pause"></div>
        <div class="dm-anim-transport">
          <button class="btn small primary" id="dm-anim-play" title="Play / Pause (Space)">${icon('play')}Play</button>
          <button class="btn small" id="dm-anim-back" title="Back to start">${icon('undo')}</button>
          <input type="range" id="dm-anim-range" min="0" max="${Math.max(0.1, total)}" step="0.05" value="${Math.min(animaticTime, total)}">
          <span class="mono dm-anim-time" id="dm-anim-time">${formatTime(animaticTime, true)} / ${formatTime(total, true)}</span>
        </div>
        <div class="dm-anim-strip" id="dm-anim-strip"></div>
      </div>`;
      const stage = mainEl.querySelector('#dm-anim-stage');
      const playBtn = mainEl.querySelector('#dm-anim-play');
      const timeEl = mainEl.querySelector('#dm-anim-time');
      const rangeEl = mainEl.querySelector('#dm-anim-range');
      const songUrl = doc.brief.song && doc.edit?.audio_mode !== 'clips' ? actions.file(doc.brief.song) : null;
      const syncPlayBtn = () => {
        if (playBtn) playBtn.innerHTML = `${icon(animaticSeq?.playing ? 'pause' : 'play')}${animaticSeq?.playing ? 'Pause' : 'Play'}`;
      };
      animaticSongKey = songKey;
      animaticSeq = new Sequencer(stage, {
        songUrl,
        songOffset: +(doc.edit?.song_start_s || 0),
        songMode: doc.edit?.audio_mode || 'song',
        fileUrl: actions.file,
        animaticOnly,
        showBeatHud: true,
        environments: doc.bible?.environments || [],
        cast: doc.cast || [],
        onTime: t => {
          animaticTime = t;
          const dur = animaticSeq?.total ?? 0;
          if (timeEl) timeEl.textContent = `${formatTime(t, true)} / ${formatTime(dur, true)}`;
          if (rangeEl) rangeEl.value = String(t);
          syncPlayBtn();
        },
        onSegment: seg => {
          mainEl.querySelectorAll('[data-anim-shot]').forEach(el => el.classList.toggle('on', el.dataset.animShot === seg.shot.id));
        },
      });
      animaticSeq.time = Math.min(animaticTime, total);
      const togglePlay = () => { animaticSeq.toggle(); syncPlayBtn(); };
      playBtn.onclick = togglePlay;
      stage.onclick = togglePlay;
      mainEl.querySelector('#dm-anim-back').onclick = () => animaticSeq.seek(0);
      rangeEl.oninput = () => animaticSeq.seek(Number(rangeEl.value));
      animaticKeyHandler = event => {
        if (event.code !== 'Space' || !showAnimatic) return;
        const tag = document.activeElement?.tagName;
        if (['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(tag)) return;
        event.preventDefault();
        togglePlay();
      };
      window.addEventListener('keydown', animaticKeyHandler);
    }
    mainEl.querySelectorAll('[data-anim-mode]').forEach(btn => {
      const wantTakes = btn.dataset.animMode === 'takes';
      btn.classList.toggle('on', wantTakes === !animaticOnly);
      btn.onclick = () => {
        animaticIncludeTakes = wantTakes;
        renderAnimatic();
      };
    });
    const metaEl = mainEl.querySelector('#dm-anim-meta');
    if (metaEl) metaEl.textContent = `${segs.length} shots · ${formatDuration(total)}`;
    if (animaticSegSig !== segSig) {
      animaticSegSig = segSig;
      animaticSeq.setContext({ environments: doc.bible?.environments || [], cast: doc.cast || [], animaticOnly, showBeatHud: true, render: false });
      animaticSeq.setTracks(doc.edit?.audio_tracks || []);
      animaticSeq.setSegments(segs);
    }
    const rangeEl = mainEl.querySelector('#dm-anim-range');
    if (rangeEl) rangeEl.max = String(Math.max(0.1, total));
    const strip = mainEl.querySelector('#dm-anim-strip');
    if (strip) {
      strip.innerHTML = segs.map((seg, i) => {
        const pv = seg.shot.previs || {};
        const takePic = !animaticOnly ? (seg.take?.poster || (seg.take?.kind === 'image' ? seg.take.path : null)) : null;
        const thumb = takePic || pv.start_keyframe?.path || pv.storyboard?.path || pv.end_keyframe?.path || null;
        return `<button class="dm-anim-tile" data-anim-shot="${esc(seg.shot.id)}" data-anim-start="${seg.start}" title="${esc(seg.shot.title || seg.shot.id)} (${formatDuration(seg.duration)}) — click to seek, double-click to edit">
          <div class="dm-anim-tile-pic">${thumb ? `<img src="${actions.file(thumb)}" alt="">` : `<span>${i + 1}</span>`}</div>
          <div class="dm-anim-tile-lbl"><span>${esc(seg.shot.title || seg.shot.id)}</span><span class="mono">${formatDuration(seg.duration)}</span></div>
        </button>`;
      }).join('') || '<span class="muted">No included shots yet.</span>';
      strip.querySelectorAll('[data-anim-shot]').forEach(tile => {
        tile.onclick = () => animaticSeq?.seek(Number(tile.dataset.animStart));
        tile.ondblclick = () => {
          showAnimatic = false;
          destroyAnimatic();
          selection = { kind: 'shot', id: tile.dataset.animShot };
          selectedBeat = null;
          syncScope();
          renderBar();
          renderTree();
          renderMain();
        };
      });
    }
  }

  function promptSection(shot) {
    const preview = promptPreview?.shot === shot.id ? promptPreview : null;
    return `<div class="dm-card">
      <div class="dm-card-head"><h3>Generation Prompt</h3><button class="btn small" id="dm-preview-prompt">Preview Prompt</button></div>
      ${preview ? `<details open><summary>Preview Diff</summary>
        <p>Saved prompt</p><pre style="white-space:pre-wrap">${esc(preview.current || '')}</pre>
        <p>Compiled prompt</p><pre style="white-space:pre-wrap">${esc(preview.reference_prompt || preview.compiled || '')}</pre>
        ${preview.image_refs?.length ? `<p class="muted">Reference images in render order</p><ol>${preview.image_refs.map(path => `<li>${esc(path.split('/').pop())}</li>`).join('')}</ol>` : ''}
        ${preview.blocking.filter(item => item.kind === 'pinned_references').map(item => `<p class="muted">${esc(item.message)}</p>`).join('')}
        ${[...preview.warnings.timing, ...preview.warnings.continuity, ...preview.warnings.capabilities].map(item => `<p class="muted">${esc(item.message)}</p>`).join('')}
        <details><summary>Model capabilities</summary><pre style="white-space:pre-wrap">${esc(JSON.stringify(preview.capabilities, null, 2))}</pre></details>
        <button class="btn primary small" id="dm-apply-prompt" ${preview.locked || !preview.compiled || preview.blocking.length ? 'disabled' : ''}>Apply Prompt</button>
      </details>` : ''}
    </div>`;
  }

  function bindPromptActions(shot) {
    mainEl.querySelector('#dm-preview-prompt').onclick = async () => {
      try {
        const preview = await api.directorPrompt(state.pid, shot.id);
        if (!destroyed && selection.id === shot.id) { promptPreview = preview; renderMain(); }
      } catch (err) { toast(err.message, 'error'); }
    };
    const apply = mainEl.querySelector('#dm-apply-prompt');
    if (apply) apply.onclick = async () => {
      apply.disabled = true;
      try {
        const result = await api.applyDirectorPrompt(state.pid, shot.id, promptPreview.token);
        if (!destroyed) { promptPreview = null; actions.applyDoc(result.doc); toast('Prompt applied.', 'ok'); }
      } catch (err) { if (!destroyed) { apply.disabled = false; toast(err.message, 'error'); } }
    };
  }

  async function loadPackage(immediate = false) {
    if (packageTimer) { clearTimeout(packageTimer); packageTimer = null; }
    const run = async () => {
      const seq = ++packageSeq;
      try {
        const res = await api.packageStatus(state.pid);
        if (destroyed || !showPackage || seq !== packageSeq) return;
        packageState = res;
        renderPackage();
      } catch (err) {
        if (!destroyed && seq === packageSeq) toast(err.message, 'error');
      }
    };
    if (immediate) return run();
    packageTimer = setTimeout(() => { packageTimer = null; if (!destroyed && showPackage) run(); }, 150);
  }

  function renderPackage() {
    const saved = packageState?.package || doc.director_package;
    const config = packagePreview || saved?.plan;
    const focused = saved?.plan.id === config?.id ? saved : null;
    const changed = !!(focused && packageState?.changed);
    const stale = focused ? new Set(packageState?.stale || []) : new Set();
    const active = focused?.state === 'running';
    const next = config?.steps.find(step => focused?.clips[step.id]?.status !== 'accepted');
    const clipStatus = next && focused?.clips[next.id]?.status;
    mainEl.innerHTML = `<div class="dm-card">
      <div class="dm-card-head"><h3>Production Package</h3><div class="dm-bar-group">
        <button class="btn small" id="dm-package-preview">Preview Package</button>
        ${selection.kind === 'shot' ? '<button class="btn small" id="dm-package-preview-shot">Preview Selected Shot</button>' : ''}
        ${packagePreview && !focused ? '<button class="btn small primary" id="dm-package-approve">Approve Package</button>' : ''}
        ${focused && !changed && !stale.size && next && !active && clipStatus !== 'review' ? '<button class="btn small primary" id="dm-package-run">Run Package</button>' : ''}
        ${active ? '<button class="btn small" id="dm-package-pause">Pause</button>' : ''}
        ${active && clipStatus === 'rendering' ? '<button class="btn small" id="dm-package-recover">Recover interrupted job</button>' : ''}
      </div></div>
      ${focused ? `<p>${esc(changed || stale.size ? 'Inputs changed. Preview and approve again.' : focused.state)} ${esc(focused.message || packageState?.reason || '')}</p>` : ''}
      <label class="muted"><input type="checkbox" id="dm-package-handoff" ${handoffPackage ? 'checked' : ''}> Run with Deepy inspection</label>
      ${config?.steps.map(step => {
        const clip = focused?.clips[step.id];
        const status = stale.has(step.id) ? 'Stale' : (clip?.status || 'Pending');
        return `<details class="dm-proposal"${clip?.status === 'review' ? ' open' : ''}>
          <summary>${esc(step.id)} · ${((step.last - step.first) / step.fps).toFixed(2)} s · ${esc(status)}</summary>
          <p>${esc(step.capabilities.template)} · ${esc(step.prompt_source)} prompt · ${step.last - step.first} frames at ${step.fps} fps</p>
          ${clip?.inspection ? `<p>${esc(clip.inspection.outcome)} · ${esc(clip.inspection.note)}</p>` : ''}
          ${step.dependencies.length ? `<p>After ${step.dependencies.map(edge => esc(edge.step || edge.shot)).join(', ')}</p>` : ''}
          <pre style="white-space:pre-wrap">${esc(step.settings.prompt)}</pre>
          ${clip?.path ? `<video controls preload="none" src="${esc(actions.file(clip.path))}" style="max-width:100%"></video>` : ''}
          ${clip?.status === 'review' && !changed && !stale.size ? `<div class="dm-bar-group">
            <button class="btn small" data-pkg-accept="${esc(step.id)}">Accept Clip</button>
            <button class="btn small" data-pkg-reject="${esc(step.id)}">Reject Clip</button>
          </div>` : ''}
          <details><summary>Settings, references and timing</summary><pre style="white-space:pre-wrap">${esc(JSON.stringify({
            settings: step.settings, cast_references: step.cast_references, assets: Object.keys(step.assets),
            song_cue: step.clip.audio_slice, capabilities: step.capabilities,
            actions: step.clip.actions, camera: step.clip.camera_track, expressions: step.clip.expression_track,
            audio: step.clip.audio_track, warnings: step.warnings
          }, null, 2))}</pre></details>
        </details>`;
      }).join('') || ''}
      ${config ? `<details><summary>Production Bible</summary><pre style="white-space:pre-wrap">${esc(JSON.stringify(config.bible, null, 2))}</pre></details>` : ''}
    </div>`;
    const act = (selector, fn) => {
      const button = mainEl.querySelector(selector);
      if (button) button.onclick = async () => {
        button.disabled = true;
        try { await fn(); }
        catch (err) { if (!destroyed) toast(err.message, 'error'); }
        finally { if (!destroyed) { button.disabled = false; if (showPackage) renderPackage(); } }
      };
    };
    const handoff = mainEl.querySelector('#dm-package-handoff');
    handoff.onchange = () => { handoffPackage = handoff.checked; };
    const runPackageAction = async (action, payload) => {
      if (packageTimer) { clearTimeout(packageTimer); packageTimer = null; }
      const seq = ++packageSeq;
      const res = await api.packageAction(state.pid, action, payload);
      if (!destroyed && seq === packageSeq) packageState = res;
      return res;
    };
    act('#dm-package-preview', async () => { packagePreview = await api.previewPackage(state.pid); });
    act('#dm-package-preview-shot', async () => { packagePreview = await api.previewPackage(state.pid, [selection.id]); });
    act('#dm-package-approve', async () => {
      await runPackageAction('approve', { token: config.id, shots: config.shots });
      packagePreview = null;
    });
    act('#dm-package-run', async () => {
      const retry = ['rendering', 'failed', 'rejected'].includes(clipStatus);
      if (retry && !await confirmDialog({ title: 'Retry this clip?', text: 'Confirm that the previous job has stopped before retrying.', ok: 'Retry' })) return;
      await runPackageAction('run', { token: config.id, handoff: handoffPackage, retry });
    });
    for (const selector of ['#dm-package-pause', '#dm-package-recover']) {
      act(selector, async () => { await runPackageAction('pause', { token: config.id }); });
    }
    for (const [attr, accept] of [['pkgAccept', true], ['pkgReject', false]]) {
      const selector = accept ? '[data-pkg-accept]' : '[data-pkg-reject]';
      act(selector, async () => {
        const step = mainEl.querySelector(selector).dataset[attr];
        await runPackageAction('review', { token: config.id, step, accept });
      });
    }
  }

  function renderMain() {
    if (showPackage) return renderPackage();
    if (showAnimatic) return renderAnimatic();
    if (showProposals) {
      mainEl.innerHTML = renderProposals();
      mainEl.querySelectorAll('[data-accept-prop]').forEach(btn => btn.onclick = async () => {
        try {
          const res = await api.acceptProposal(state.pid, btn.dataset.acceptProp);
          if (!destroyed && res?.doc) { doc = res.doc; actions.applyDoc(res.doc); toast('Proposal accepted.', 'ok'); refreshValidation(true); }
        } catch (err) { toast(err.message, 'error', 6000); }
      });
      mainEl.querySelectorAll('[data-reject-prop]').forEach(btn => btn.onclick = async () => {
        try {
          const res = await api.rejectProposal(state.pid, btn.dataset.rejectProp);
          if (!destroyed && res?.doc) { doc = res.doc; actions.applyDoc(res.doc); toast('Proposal rejected.', 'info'); }
        } catch (err) { toast(err.message, 'error', 6000); }
      });
      return;
    }
    if (selection.kind === 'bible') return renderBibleDomain(selection.id);
    if (selection.kind === 'scene') {
      const sc = (doc.scenes || []).find(s => s.id === selection.id);
      if (sc) return renderScene(sc);
    }
    if (selection.kind === 'shot') {
      const sh = (doc.shots || []).find(s => s.id === selection.id);
      if (sh) return renderShot(sh);
    }
    mainEl.innerHTML = '<div class="dm-card"><p class="muted">Select a Production Bible domain, Scene, or Shot on the left.</p></div>';
  }

  renderBar();
  renderTree();
  renderMain();
  syncScope();
  refreshValidation(true);

  return {
    update(nextDoc) {
      const revChanged = !doc || nextDoc.revision !== doc.revision;
      doc = nextDoc;
      if (revChanged) {
        promptPreview = null;
        packagePreview = null;
      }
      if (showPackage) loadPackage();
      renderBar();
      renderTree();
      if (showAnimatic || !isEditingMain()) renderMain();
      refreshValidation();
    },
    suspend() {
      animaticSeq?.pause();
      const playBtn = mainEl.querySelector('#dm-anim-play');
      if (playBtn) playBtn.innerHTML = `${icon('play')}Play`;
    },
    destroy() {
      destroyed = true;
      if (validationTimer) { clearTimeout(validationTimer); validationTimer = null; }
      if (packageTimer) { clearTimeout(packageTimer); packageTimer = null; }
      destroyAnimatic();
      state.directorScope = null;
      actions.refreshDirector();
    },
  };
}

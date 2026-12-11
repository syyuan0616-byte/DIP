/* 选题2 Demo 前端交互：输入、预览、显示各阶段输出 */
(function () {
  const $ = (id) => document.getElementById(id);
  let currentSrc = '';
  let inputVersion = 0;
  let cameraRequest = 0;
  let scene = 'general';
  let autoDetector = false;
  let audioCtx = null;
  let alarmNodes = [];

  function setStatus(text, isError) {
    const el = $('status');
    el.textContent = text;
    el.className = 'status' + (isError ? ' error' : '');
  }

  function closeCamera() {
    cameraRequest++;
    const video = $('cameraPreview');
    if (video.srcObject) video.srcObject.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    $('inputPreview').classList.remove('camera-open');
    $('cameraShutter').disabled = true;
    $('captureBtn').disabled = false;
    $('captureBtn').textContent = '摄像头抓拍';
  }

  function resetDrivingResult() {
    inputVersion++;
    clearRisk();
    $('noLead').hidden = true;
    $('noLeadReason').textContent = '';
    for (const id of ['mCategory','mConf','mDist','mDistModel','mBBox','mSpeed','mTTC']) {
      $(id).textContent = '—';
    }
    $('mTTCLabel').textContent = '碰撞时间 TTC';
    for (const img of document.querySelectorAll('.output-panel img')) img.removeAttribute('src');
    for (const id of ['modelNotes','modelCompare','modelCompareTitle']) $(id).style.display = 'none';
  }

  function setImage(url) {
    if (scene === 'driving') resetDrivingResult();
    else inputVersion++;
    closeCamera();
    currentSrc = url;
    $('preview').src = url;
    $('preview').style.display = 'block';
    $('previewEmpty').style.display = 'none';
  }

  // 模型目录：三类任务的下拉框（不可用项置灰，悬停看原因）
  function fillSelect(sel, items) {
    sel.innerHTML = '';
    items.forEach(it => {
      const o = document.createElement('option');
      o.value = it.id;
      const base = it.available ? it.label : it.label + '（未安装）';
      o.textContent = (it.available && it.kind !== 'traditional' && it.speed)
        ? base + ' · ' + it.speed
        : base;
      if (!it.available) { o.disabled = true; o.title = it.reason; }
      else if (it.kind !== 'traditional') { o.title = it.brief + '（实测 ' + it.speed + '）'; }
      sel.appendChild(o);
    });
    const firstOk = items.find(i => i.available) || items[0];
    sel.value = firstOk.id;
  }

  function labelOf(task, id) {
    if (!CATALOG || !CATALOG.tasks[task]) return id;
    const m = CATALOG.tasks[task].find(x => x.id === id);
    return m ? m.label : id;
  }

  // ---------- 场景模式与行车风险 ----------
  const SCENE_HINT = {
    general: '通用场景：检测目标并估计距离。',
    driving: '行车：TTC = 距离 ÷ 车速（前车静止）。仅确认有效前车后使用 Metric3D / ZoeDepth 的米制距离预警。网页显示当前模型输出，报告中的雷达校准属于离线实验。< 4 s 提醒 / < 2.5 s 警告 / < 1.5 s 严重警告。检测器建议 YOLO-World 或 Grounding DINO。'
  };

  function updateSamples() {
    const allowed = scene === 'driving' ? ['driving'] : ['red_cup', 'person'];
    const buttons = Array.from(document.querySelectorAll('.samples button'));
    const previous = buttons.find(button => button.classList.contains('active'));
    buttons.forEach(button => {
      button.hidden = !allowed.includes(button.dataset.sample);
    });
    if (!currentSrc || (previous && previous.hidden && currentSrc === previous.dataset.src)) {
      const first = buttons.find(button => !button.hidden);
      if (first) first.click();
    }
  }

  function setScene(next) {
    if (scene !== next) {
      resetDrivingResult();
      setStatus('请选择图片并开始处理');
    }
    scene = next === 'driving' ? 'driving' : 'general';
    document.querySelectorAll('.seg-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.scene === scene);
    });
    document.querySelectorAll('.driving-only').forEach(el => {
      el.hidden = scene !== 'driving';
    });
    $('sceneHint').textContent = SCENE_HINT[scene];
    updateSamples();
    if (scene === 'driving') {
      const p = $('prompt').value.trim();
      if (!p || p === 'red cup' || p === 'the person') $('prompt').value = 'car';
      autoPickDetector();
    } else {
      if (autoDetector) {
        $('selDetector').value = 'traditional';
        autoDetector = false;
      }
      clearRisk();
      $('mSpeed').textContent = '—';
      $('mTTC').textContent = '—';
      $('mTTCLabel').textContent = '碰撞时间 TTC';
    }
  }

  // 行车场景默认用开放词表检测器：传统颜色分割在街景里不可靠
  function autoPickDetector() {
    if (scene !== 'driving') return;
    const sel = $('selDetector');
    if (!sel || sel.value !== 'traditional') return;
    const opts = Array.from(sel.options);
    const pick = opts.find(o => o.value === 'yolo_world' && !o.disabled)
      || opts.find(o => o.value === 'grounding_dino' && !o.disabled);
    if (pick) { sel.value = pick.value; autoDetector = true; }
  }

  function ensureAudio() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      audioCtx = new AC();
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
    return audioCtx;
  }

  function stopAlarm() {
    alarmNodes.forEach(n => { try { n.stop(); } catch (e) { /* 已停止 */ } });
    alarmNodes = [];
  }

  function playAlarm() {
    const ctx = ensureAudio();
    if (!ctx) return;
    stopAlarm();
    const t0 = ctx.currentTime + 0.02;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sawtooth';
    for (let i = 0; i < 3; i++) {
      osc.frequency.setValueAtTime(880, t0 + i * 0.62);
      osc.frequency.setValueAtTime(620, t0 + i * 0.62 + 0.31);
    }
    gain.gain.setValueAtTime(0.0001, t0);
    gain.gain.exponentialRampToValueAtTime(0.11, t0 + 0.04);
    gain.gain.setValueAtTime(0.11, t0 + 1.8);
    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 1.9);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t0);
    osc.stop(t0 + 1.95);
    alarmNodes.push(osc);
    osc.onended = () => { alarmNodes = alarmNodes.filter(n => n !== osc); };
  }

  function clearRisk() {
    document.body.classList.remove('flash-notice', 'flash-warning', 'flash-severe');
    $('riskModal').hidden = true;
    stopAlarm();
  }

  function showRisk(risk, data) {
    clearRisk();
    if (data.lead_valid !== true || !Number.isFinite(data.ttc_s) ||
        data.ttc_source !== 'model' || !Number.isFinite(data.ttc_distance_m) ||
        !risk || !risk.level || risk.level === 'none' || risk.level === 'safe') return;
    document.body.classList.add('flash-' + risk.level);
    $('riskCard').className = 'risk-card risk-' + risk.level;
    $('riskTitle').textContent = risk.label;
    $('riskMsg').textContent = risk.message;
    const srcLabel = labelOf('depth', (data.model_status || {}).depth);
    const ttcDist = data.ttc_distance_m;
    $('riskDistLabel').textContent = '目标距离（' + srcLabel + '）';
    $('riskDist').textContent = ttcDist.toFixed(2) + ' m';
    $('riskSpeed').textContent = data.speed_kmh == null ? '—' : data.speed_kmh.toFixed(0) + ' km/h';
    $('riskTTC').textContent = data.ttc_s == null ? '—' : data.ttc_s.toFixed(2) + ' s';
    $('riskModal').hidden = false;
    if (risk.level === 'severe') playAlarm();
    setTimeout(() => $('riskClose').focus(), 30);
  }

  let CATALOG = null;

  // 可分享的预设链接：?sample=red_cup&detector=yolo_world&segmenter=sam2&depth=metric3d&auto=1
  // 用于演示 / 截图复现；不带参数时行为与原来完全一致。
  const QS = new URLSearchParams(location.search);
  const READY = { catalog: false, samples: false };
  function applyPreset() {
    // 场景预设：?scene=driving&speed=30（先切场景，再覆盖三路模型，避免被自动检测器顶掉）
    const wantScene = QS.get('scene');
    if (wantScene) setScene(wantScene);
    const wantSpeed = QS.get('speed');
    if (wantSpeed) $('speed').value = wantSpeed;
    const picks = { detector: $('selDetector'), segmenter: $('selSegmenter'), depth: $('selDepth') };
    Object.keys(picks).forEach(task => {
      const want = QS.get(task);
      const sel = picks[task];
      if (!want || !sel) return;
      const opt = Array.from(sel.options).find(o => o.value === want && !o.disabled);
      if (opt) sel.value = want;
    });
  }
  function maybeAutoRun() {
    if (!READY.catalog || !READY.samples) return;
    const stem = QS.get('sample');
    if (stem) {
      const btn = Array.from(document.querySelectorAll('.samples button'))
        .find(b => !b.hidden && b.dataset.sample === stem);
      if (btn) btn.click();
    }
    const auto = QS.get('auto');
    if (auto === '1' || auto === 'true') setTimeout(() => $('runBtn').click(), 120);
  }

  (async () => {
    try {
      const r = await fetch('/api/models');
      CATALOG = await r.json();
      if (!CATALOG.tasks) throw new Error('目录为空');
      fillSelect($('selDetector'), CATALOG.tasks.detector);
      fillSelect($('selSegmenter'), CATALOG.tasks.segmenter);
      fillSelect($('selDepth'), CATALOG.tasks.depth);
      applyPreset();
      autoPickDetector();
      let total = 0, ready = 0;
      ['detector', 'segmenter', 'depth'].forEach(k => {
        CATALOG.tasks[k].forEach(m => {
          if (m.id === 'traditional') return;
          total++; if (m.available) ready++;
        });
      });
      $('modelHint').textContent = ready === total
        ? '模型全部就绪（' + ready + '/' + total + '），各组按实测耗时从快到慢排列；不选则走传统方法'
        : '已就绪 ' + ready + '/' + total + '，未安装项在列表中置灰（悬停可看原因）';
    } catch (e) {
      $('modelHint').textContent = '模型状态探测失败，仍可使用传统方法。';
    }
    READY.catalog = true;
    maybeAutoRun();
  })();

  // 示例图
  fetch('/api/samples')
    .then(r => r.json())
    .then(data => {
      const box = $('samples');
      box.innerHTML = '';
      data.samples.forEach(s => {
        const b = document.createElement('button');
        const names = { red_cup: '红杯子场景', person: '人物场景', driving: '行车场景' };
        b.textContent = names[s.name] || s.name;
        b.dataset.src = s.src;
        b.dataset.sample = s.name;
        b.onclick = () => {
          document.querySelectorAll('.samples button').forEach(x => x.classList.remove('active'));
          b.classList.add('active');
          setImage(s.src);
          $('prompt').value = { red_cup: 'red cup', person: 'the person', driving: 'car' }[s.name] || $('prompt').value;
          setStatus('已载入示例：' + s.name);
        };
        box.appendChild(b);
      });
      updateSamples();
      READY.samples = true;
      maybeAutoRun();
    })
    .catch(() => setStatus('示例列表加载失败，请手动上传图片', true));

  $('fileInput').onchange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => { setImage(reader.result); setStatus('已载入本地图片：' + f.name); };
    reader.readAsDataURL(f);
  };

  document.querySelectorAll('.chip').forEach(b => {
    b.onclick = () => { $('prompt').value = b.dataset.prompt; };
  });

  document.querySelectorAll('.seg-btn').forEach(b => {
    b.onclick = () => setScene(b.dataset.scene);
  });

  $('riskClose').onclick = clearRisk;
  $('riskModal').onclick = (e) => { if (e.target === $('riskModal')) clearRisk(); };
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') clearRisk(); });

  if (QS.get('speed')) $('speed').value = QS.get('speed');
  setScene(QS.get('scene') || 'general');

  $('fov').oninput = () => { $('fovVal').textContent = $('fov').value + '°'; };

  $('captureBtn').onclick = async () => {
    const button = $('captureBtn');
    const video = $('cameraPreview');
    if (video.srcObject) {
      closeCamera();
      setStatus('已关闭摄像头预览');
      return;
    }
    if (scene === 'driving') resetDrivingResult();
    const request = ++cameraRequest;
    button.disabled = true;
    let frameTimeout;
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('请通过 localhost 或 HTTPS 打开网页');
      }
      setStatus('正在请求摄像头权限…');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false
      });
      if (request !== cameraRequest) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      video.srcObject = stream;
      $('inputPreview').classList.add('camera-open');
      await Promise.race([
        video.play(),
        new Promise((_, reject) => {
          frameTimeout = setTimeout(() => reject(new Error('等待摄像头画面超时')), 8000);
        })
      ]);
      if (request !== cameraRequest) return;
      if (!video.videoWidth || !video.videoHeight) throw new Error('摄像头画面尚未就绪');
      $('cameraShutter').disabled = false;
      button.textContent = '关闭摄像头';
      setStatus('对准目标后，点击预览下方的圆形快门');
    } catch (err) {
      if (request === cameraRequest) {
        closeCamera();
        setStatus('摄像头预览失败：' + err.message, true);
      }
    } finally {
      clearTimeout(frameTimeout);
      if (request === cameraRequest) button.disabled = false;
    }
  };

  $('cameraShutter').onclick = () => {
    const video = $('cameraPreview');
    if (!video.srcObject || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    clearRisk();
    document.querySelectorAll('.samples button.active')
      .forEach(sample => sample.classList.remove('active'));
    setImage(canvas.toDataURL('image/jpeg', 0.92));
    setStatus('已拍照，可点击“开始处理”');
  };

  window.addEventListener('pagehide', closeCamera);

  $('runBtn').onclick = async () => {
    if ($('inputPreview').classList.contains('camera-open')) {
      setStatus('请先点击预览底部的快门拍照', true);
      return;
    }
    if (!currentSrc) { setStatus('请先选择图片', true); return; }
    let speedVal = null;
    if (scene === 'driving') {
      speedVal = Number($('speed').value);
      if (!Number.isFinite(speedVal) || speedVal <= 0) {
        setStatus('行车场景请先填写有效车速（km/h）', true);
        $('speed').focus();
        return;
      }
      ensureAudio();
    }
    if (scene === 'driving') resetDrivingResult();
    const version = inputVersion;
    const det = $('selDetector').value;
    const seg = $('selSegmenter').value;
    const dep = $('selDepth').value;
    const anyModel = det !== 'traditional' || seg !== 'traditional' || dep !== 'traditional';
    setStatus(anyModel ? '处理中…（首次加载某个模型需 10~60 秒）' : '处理中…（传统方法约 1~2 秒）');
    $('runBtn').disabled = true;
    try {
      const resp = await fetch('/api/process', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image: currentSrc,
          prompt: $('prompt').value,
          fov: Number($('fov').value),
          real_height: $('realHeight').value,
          detector: det,
          segmenter: seg,
          depth: dep,
          scene: scene,
          speed_kmh: speedVal
        })
      });
      const data = await resp.json();
      if (version !== inputVersion) return;
      if (!resp.ok) throw new Error(data.error || '处理失败');

      if (data.scene === 'driving' && data.lead_valid !== true) {
        clearRisk();
        $('noLeadReason').textContent = (data.model_notes || []).join('；');
        $('noLead').hidden = false;
        setStatus('未检测到有效前车');
        return;
      }
      $('mCategory').textContent = data.category_cn + ' / ' + data.category;
      $('mConf').textContent = data.confidence.toFixed(2);
      $('mDist').textContent = data.distance_m.toFixed(2) + ' m';
      $('mDistModel').textContent = (data.distance_model_m == null)
        ? '—' : data.distance_model_m.toFixed(2) + ' m';
      $('mBBox').textContent = data.bbox_original.join(', ');
      if (data.scene === 'driving') {
        const ttcSrc = data.ttc_source === 'model'
          ? labelOf('depth', (data.model_status || {}).depth)
          : '';
        $('mSpeed').textContent = data.speed_kmh == null ? '—' : data.speed_kmh.toFixed(0) + ' km/h';
        $('mTTC').textContent = data.ttc_s == null ? '不可用' : data.ttc_s.toFixed(2) + ' s';
        $('mTTCLabel').textContent = '碰撞时间 TTC' + (ttcSrc ? '（' + ttcSrc + '）' : '');
      }

      const map = {
        outDetection: 'detection', outSegmentation: 'segmentation',
        outDepth: 'depth', outDistance: 'distance', outColorMask: 'color_mask',
        outEdges: 'edges', outGrabcut: 'grabcut', outHorizon: 'horizon',
        outDepthBase: 'depth_base'
      };
      Object.keys(map).forEach(id => { $(id).src = data.images[map[id]]; });

      const st = data.model_status || {};
      const segUsed = st.segmenter && st.segmenter !== 'traditional';
      const depUsed = st.depth && st.depth !== 'traditional';
      const detUsed = st.detector && st.detector !== 'traditional';
      const hasModel = Boolean(segUsed || depUsed || detUsed);

      $('modelCompareTitle').style.display = hasModel ? '' : 'none';
      $('modelCompare').style.display = hasModel ? '' : 'none';
      if (hasModel) {
        $('outTraditionalMask').src = data.images.traditional_mask;
        if (data.images.depth_model) {
          $('outDepthModel').src = data.images.depth_model;
          $('outDepthModel').style.display = '';
          $('capDepthModel').textContent = labelOf('depth', st.depth) + ' 深度图' +
            (data.depth_kind === 'metric' ? '（绝对深度，米）' : '（相对深度）');
        } else {
          $('outDepthModel').style.display = 'none';
          $('capDepthModel').textContent = '未启用深度模型';
        }
      }

      if (data.model_notes && data.model_notes.length) {
        $('modelNotes').style.display = '';
        $('modelNotes').textContent = '模型链路：' + data.model_notes.join('；');
      } else {
        $('modelNotes').style.display = 'none';
      }

      const used = [];
      if (detUsed) used.push(labelOf('detector', st.detector));
      if (segUsed) used.push(labelOf('segmenter', st.segmenter));
      if (depUsed) used.push(labelOf('depth', st.depth));
      const t = data.timings_ms || {};
      const tText = Object.keys(t).length
        ? '（' + Object.keys(t).map(k => k + ' ' + t[k] + 'ms').join('，') + '）' : '';
      const ttcSrcText = data.ttc_source === 'model'
        ? labelOf('depth', (data.model_status || {}).depth)
        : '';
      const riskText = (data.scene === 'driving' && data.ttc_s != null)
        ? '，TTC ' + data.ttc_s.toFixed(2) + ' s（' + (data.risk ? data.risk.label : '') +
          '，距离来自' + ttcSrcText + '）'
        : (data.scene === 'driving' ? '，报警未计算：需要有效的米制模型距离' : '');

      setStatus('完成：' + data.category_cn + ' 置信度 ' + data.confidence.toFixed(2) +
        '，几何距离 ' + data.distance_m.toFixed(2) + ' m' +
        (data.distance_model_m != null ? '，模型测距 ' + data.distance_model_m.toFixed(2) + ' m' : '') +
        riskText +
        '；模型：' + (used.length ? used.join(' + ') : '未使用') + tText);
      if (data.scene === 'driving') showRisk(data.risk, data);
    } catch (err) {
      if (version === inputVersion) setStatus('出错：' + err.message, true);
    } finally {
      $('runBtn').disabled = false;
    }
  };
})();

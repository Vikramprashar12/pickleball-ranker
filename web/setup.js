import { api, clock, el } from "./api.js";
import { keepAwake, openCamera, recordClip, SessionRecorder } from "./camera.js";

const SPIN_MS = 8000;
const CORNERS = ["near left", "near right", "far right", "far left"];
const STEPS = ["Players", "Court", "Record"];

/** Walks through registration, court corners and recording. Returns a cleanup function. */
export function setupView(main, session) {
  let stream = null;
  let step = session.corners ? 2 : 0;
  let players = session.players.map((p) => p.name);
  let closed = false;
  let release = () => {};
  let recorder = null;

  const warn = (e) => {
    if (recorder?.recording || recorder?.waiting.length) e.preventDefault();
  };
  window.addEventListener("beforeunload", warn);

  const video = el("video", { autoplay: true, muted: true, playsInline: true });
  const problem = el("p", { className: "bad", role: "alert" });

  async function camera() {
    if (stream?.getVideoTracks()[0].readyState !== "live") {
      stream = await openCamera();
      if (closed) stream.getTracks().forEach((t) => t.stop());
      video.srcObject = stream;
    }
    return stream;
  }

  async function attempt(action) {
    problem.textContent = "";
    try {
      await action();
    } catch (e) {
      problem.textContent = e.message;
    }
  }

  function show(...content) {
    main.replaceChildren(
      el(
        "ol",
        { className: "steps" },
        STEPS.map((name, i) => el("li", { "aria-current": i === step ? "step" : null }, name)),
      ),
      ...content,
      problem,
    );
  }

  function go(next) {
    step = next;
    [playersStep, courtStep, recordStep][step]();
    attempt(camera);
  }

  function playersStep() {
    const name = el("input", { type: "text", maxLength: 40, placeholder: "Name", ariaLabel: "Player name" });
    const consent = el("input", { type: "checkbox" });
    const countdown = el("div", { className: "big", ariaLive: "assertive" });
    const list = el("p", { className: "muted" });
    const next = el("button", { onclick: () => go(1) }, "Next: mark the court");
    const refresh = () => {
      list.textContent = players.length ? `Registered: ${players.join(", ")}` : "Nobody yet.";
      next.className = players.length >= 4 ? "primary" : "";
      next.disabled = players.length < 2;
    };
    const record = el("button", { className: "primary" }, "Record spin");
    record.onclick = () =>
      attempt(async () => {
        const who = name.value.trim();
        if (!who) throw new Error("Type the player's name first");
        if (!consent.checked) throw new Error("The player has to agree to being recorded first");
        record.disabled = true;
        try {
          const live = await camera();
          for (const n of [3, 2, 1]) {
            countdown.textContent = n;
            await new Promise((r) => setTimeout(r, 1000));
          }
          countdown.textContent = "Spin";
          const clip = await recordClip(live, SPIN_MS);
          countdown.textContent = "";
          const form = new FormData();
          form.set("name", who);
          form.set("consent", "yes");
          form.set("clip", new Blob([clip], { type: clip.type.split(";")[0] }), "spin");
          players = (await api("POST", `/sessions/${session.id}/players`, form)).players;
          name.value = "";
          consent.checked = false;
          refresh();
        } finally {
          countdown.textContent = "";
          record.disabled = false;
        }
      });
    refresh();
    show(
      el("h1", {}, "Register each player"),
      el("p", {}, "Stand about 2 m from the camera, in the clothes you'll play in. Turn one full circle while it records."),
      el("div", { className: "stage" }, video, countdown),
      el(
        "div",
        { className: "card" },
        name,
        el(
          "label",
          { className: "check" },
          consent,
          el("span", {}, "This player agrees to being filmed, and to the video and a record of their clothing being stored on this server."),
        ),
        record,
      ),
      list,
      next,
    );
  }

  function courtStep() {
    const canvas = el("canvas");
    const hint = el("p", { ariaLive: "polite" });
    const save = el("button", { className: "primary", disabled: true }, "Save corners");
    const picture = new Image();
    const freeze = el("button", {}, "Take picture");
    let points = [];
    let held = -1;

    const draw = () => {
      const c = canvas.getContext("2d");
      c.drawImage(picture, 0, 0);
      const r = canvas.width / 90;
      c.lineWidth = r / 3;
      c.strokeStyle = c.fillStyle = "#d8ff3e";
      c.beginPath();
      points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
      if (points.length === 4) c.closePath();
      c.stroke();
      for (const [x, y] of points) {
        c.beginPath();
        c.arc(x, y, r, 0, 7);
        c.stroke();
        c.fillRect(x - r / 8, y - r / 8, r / 4, r / 4);
      }
      hint.textContent =
        points.length < 4
          ? `Tap the ${CORNERS[points.length]} corner of the court.`
          : "Drag any corner to adjust it, then save.";
      save.disabled = points.length < 4;
    };
    const at = (e) => {
      const box = canvas.getBoundingClientRect();
      const scale = canvas.width / box.width;
      return [(e.clientX - box.left) * scale, (e.clientY - box.top) * scale];
    };
    canvas.onpointerdown = (e) => {
      const p = at(e);
      canvas.setPointerCapture(e.pointerId);
      const near = points.map((q) => Math.hypot(q[0] - p[0], q[1] - p[1]));
      const closest = near.indexOf(Math.min(...near));
      if (points.length === 4 || near[closest] < canvas.width / 30) held = closest;
      else held = points.push(p) - 1;
      points[held] = p;
      draw();
    };
    canvas.onpointermove = (e) => {
      if (held < 0) return;
      points[held] = at(e);
      draw();
    };
    canvas.onpointerup = canvas.onpointercancel = () => (held = -1);

    const stage = el("div", { className: "stage" }, video);
    freeze.onclick = () =>
      attempt(async () => {
        if (stage.contains(canvas)) {
          stage.replaceChildren(video);
          video.play();
          points = [];
          save.disabled = true;
          freeze.textContent = "Take picture";
          hint.textContent = "";
          return;
        }
        await camera();
        if (!video.videoWidth) throw new Error("The camera isn't ready yet. Try again in a second");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext("2d").drawImage(video, 0, 0);
        picture.src = canvas.toDataURL("image/jpeg", 0.92);
        await picture.decode();
        stage.replaceChildren(canvas);
        freeze.textContent = "Retake";
        draw();
      });
    save.onclick = () =>
      attempt(async () => {
        await api("PUT", `/sessions/${session.id}/court`, {
          corners: points,
          width: canvas.width,
          height: canvas.height,
        });
        go(2);
      });
    show(
      el("h1", {}, "Mark the court"),
      el("p", {}, "Put the phone where it will stay, sideways, about 3 m up and as far behind one baseline as you can. The whole court should fit, with space around it. Don't move the phone after this."),
      stage,
      hint,
      el("div", { className: "row" }, freeze, save, el("button", { onclick: () => go(0) }, "Back")),
    );
  }

  function recordStep() {
    const time = el("div", { className: "live", hidden: true });
    const status = el("p", { className: "muted", ariaLive: "polite" });
    const button = el("button", { className: "primary" }, "Start recording");
    const back = el("button", { onclick: () => go(1) }, "Mark the court again");
    const finish = el("button", { hidden: true }, "Finish session");
    let elapsed = 0;
    let startedAt = 0;

    const update = () => {
      const waiting = recorder.waiting.length;
      status.textContent = recorder.fatal
        ? `Upload stopped: ${recorder.fatal.message}`
        : recorder.offline
          ? `Connection lost. ${waiting} pieces waiting, and it will keep trying.`
          : waiting > 1
            ? `${waiting} pieces waiting to upload.`
            : "Uploading as you play.";
      if (!recorder.recording && !button.disabled) {
        button.textContent = "Resume recording";
        button.hidden = false;
        problem.textContent = "Recording stopped. Resume it, or finish the session.";
        if (startedAt) elapsed += Date.now() - startedAt;
        startedAt = 0;
      }
    };
    const timer = setInterval(() => {
      time.textContent = clock((elapsed + (startedAt ? Date.now() - startedAt : 0)) / 1000);
    }, 500);

    button.onclick = () =>
      attempt(async () => {
        const live = await camera();
        recorder ??= new SessionRecorder(session.id, update);
        recorder.start(live);
        release();
        release = keepAwake();
        startedAt = Date.now();
        time.hidden = finish.hidden = false;
        button.hidden = back.hidden = true;
        update();
      });
    finish.onclick = () =>
      attempt(async () => {
        button.disabled = finish.disabled = true;
        try {
          status.textContent = "Sending the last of the video. Keep this page open.";
          await recorder.stop();
          await api("POST", `/sessions/${session.id}/finish`, { chunks: recorder.counts });
          clearInterval(timer);
          window.dispatchEvent(new Event("hashchange"));
        } finally {
          button.disabled = finish.disabled = false;
        }
      });
    show(
      el("h1", {}, "Record the session"),
      el("p", {}, "Plug the phone in and stay on this page. Switching apps stops the camera."),
      el("div", { className: "stage" }, video),
      time,
      status,
      el("div", { className: "row" }, button, finish, back),
    );
  }

  go(step);
  return () => {
    closed = true;
    release();
    window.removeEventListener("beforeunload", warn);
    stream?.getTracks().forEach((t) => t.stop());
  };
}

import { api, clock, el, fill } from "./api.js";
import { setupView } from "./setup.js";

const main = document.getElementById("main");
let cleanup = () => {};
let visit = 0;

const STATUS = {
  setup: "Not recorded yet",
  queued: "Waiting to be processed",
  processing: "Processing",
  done: "Done",
  failed: "Failed",
};
const when = (iso) =>
  new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

async function route() {
  cleanup();
  cleanup = () => {};
  const here = ++visit;
  const id = location.hash.match(/^#\/session\/([0-9a-f]+)$/)?.[1];
  try {
    await (id ? sessionPage(id, here) : homePage(here));
  } catch (e) {
    if (here === visit) {
      fill(main, el("p", { className: "bad", role: "alert" }, e.message));
    }
  }
}

async function homePage(here) {
  const [board, sessions] = await Promise.all([api("GET", "/leaderboard"), api("GET", "/sessions")]);
  if (here !== visit) return;
  const start = el("button", { className: "primary" }, "New session");
  start.onclick = async () => {
    start.disabled = true;
    try {
      location.hash = `#/session/${(await api("POST", "/sessions")).id}`;
    } catch (e) {
      start.disabled = false;
      start.after(el("p", { className: "bad", role: "alert" }, e.message));
    }
  };
  fill(
    main,
    el("h1", {}, "Leaderboard"),
    board.length
      ? el("div", { className: "card scroll" }, boardTable(board))
      : el("p", { className: "muted" }, "Record a session and its players will be ranked here."),
    board.length
      ? el("p", { className: "muted" }, "Rating is credit earned per rally, averaged over each player's last 5 sessions.")
      : null,
    start,
    el("h2", {}, "Sessions"),
    sessions.length
      ? el(
          "div",
          { className: "card scroll" },
          el(
            "table",
            {},
            sessions.map((s) =>
              el(
                "tr",
                {},
                el("td", { className: "name" }, el("a", { href: `#/session/${s.id}` }, when(s.created))),
                el("td", {}, `${s.players} players`),
                el("td", {}, STATUS[s.status]),
              ),
            ),
          ),
        )
      : el("p", { className: "muted" }, "None yet."),
  );
}

function table(head, rows) {
  const cell = (tag) => (text, i) => el(tag, { className: i === head.nameAt ? "name" : "" }, String(text));
  return el(
    "table",
    {},
    el("thead", {}, el("tr", {}, head.names.map(cell("th")))),
    el("tbody", {}, rows.map((r) => el("tr", {}, r.map(cell("td"))))),
  );
}

const boardTable = (board) =>
  table(
    { names: ["", "Player", "Rating", "Sessions"], nameAt: 1 },
    board.map((r) => [r.rank, r.name, r.rating.toFixed(2), r.sessions]),
  );

async function sessionPage(id, here) {
  const session = await api("GET", `/sessions/${id}`);
  if (here !== visit) return;
  if (session.status === "setup") {
    cleanup = setupView(main, session);
    return;
  }
  if (session.status === "done") {
    results(session);
    return;
  }
  const failed = session.status === "failed";
  const retry = el("button", { className: "primary" }, "Try again");
  retry.onclick = async () => {
    await api("POST", `/sessions/${id}/finish`, { chunks: [0] });
    route();
  };
  fill(
    main,
    el("h1", {}, STATUS[session.status]),
    failed
      ? el("p", { className: "bad" }, session.error)
      : el(
          "p",
          {},
          session.status === "processing" && session.progress
            ? `${clock(session.progress)} of video watched so far. You can close this page.`
            : "You can close this page and come back later.",
        ),
    failed ? retry : null,
  );
  if (!failed) {
    const timer = setTimeout(route, 4000);
    cleanup = () => clearTimeout(timer);
  }
}

function results(session) {
  const { report } = session;
  const save = async (path, body, control) => {
    control.disabled = true;
    try {
      const updated = await api("PUT", `/sessions/${session.id}${path}`, body);
      const y = scrollY;
      results({ ...session, report: updated });
      scrollTo(0, y);
    } catch (e) {
      control.disabled = false;
      alert(e.message);
    }
  };

  const review = report.rallies.filter((r) => r.review.length);
  fill(
    main,
    el("h1", {}, "Session results"),
    el("p", { className: "muted" }, `${when(session.created)}, ${report.rallies.length} rallies`),
    report.players.length
      ? el(
          "div",
          { className: "card scroll" },
          table(
            { names: ["Player", "Score", "Won", "Winners", "Errors"], nameAt: 0 },
            report.players.map((p) => [p.name, p.score.toFixed(2), `${p.won} of ${p.rallies}`, p.winners, p.errors]),
          ),
        )
      : el("p", {}, "No named players yet. Name them below and the scores will appear."),
    shotTable(report.players),
    review.length
      ? el(
          "section",
          {},
          el("h2", {}, `Rallies to check (${review.length})`),
          el("p", { className: "muted" }, "Say how the last shot ended. Scores update straight away."),
          review.map((r) => reviewCard(session, r, save)),
        )
      : null,
    el("h2", {}, "Who is who"),
    el("p", { className: "muted" }, "Fix a name if the wrong player is shown. One player can appear more than once."),
    el(
      "div",
      { className: "tracks" },
      report.tracks.map((t) => trackCard(session, t, save)),
    ),
  );
}

function shotTable(players) {
  const kinds = [...new Set(players.flatMap((p) => Object.keys(p.shots)))];
  if (!kinds.length) return null;
  const title = (k) => k[0].toUpperCase() + k.slice(1);
  return el(
    "section",
    {},
    el("h2", {}, "Shots that landed in or came back"),
    el(
      "div",
      { className: "card scroll" },
      table(
        { names: ["Player", ...kinds.map(title)], nameAt: 0 },
        players.map((p) => [
          p.name,
          ...kinds.map((k) => {
            const s = p.shots[k];
            return s ? `${Math.round((100 * s.passed) / s.total)}% of ${s.total}` : "";
          }),
        ]),
      ),
    ),
  );
}

function reviewCard(session, rally, save) {
  const last = rally.shots.at(-1);
  const choice = (ending, label) => {
    const b = el("button", {}, label);
    b.onclick = () => save(`/rallies/${rally.id}`, { ending }, b);
    return b;
  };
  const watch = el("button", {}, "Watch");
  watch.onclick = () =>
    watch.replaceWith(
      el("video", {
        src: `/api/sessions/${session.id}/rallies/${rally.id}/clip.mp4`,
        controls: true,
        autoplay: true,
        muted: true,
        playsInline: true,
      }),
    );
  return el(
    "div",
    { className: "card review" },
    el("strong", {}, `${clock(rally.start)}: last shot was a ${last.type} by ${last.player}`),
    rally.review.map((reason) => el("p", { className: "muted" }, `${reason}.`)),
    watch,
    el(
      "div",
      { className: "row" },
      choice("pass", "It was good"),
      choice("fail", "It missed"),
      choice("void", "Don't count it"),
    ),
  );
}

function trackCard(session, track, save) {
  const names = [...new Set([...session.players.map((p) => p.name), ...session.report.tracks.map((t) => t.name)])];
  const select = el(
    "select",
    { ariaLabel: "Player name" },
    el("option", { value: "" }, "No name"),
    names.filter(Boolean).map((n) => el("option", { value: n, selected: n === track.name }, n)),
  );
  select.onchange = () => save(`/tracks/${track.id}`, { name: select.value || null }, select);
  return el(
    "figure",
    {},
    el("img", { src: `/api/sessions/${session.id}/tracks/${track.id}.jpg`, alt: "", loading: "lazy" }),
    el("figcaption", { className: "muted" }, `${clock(track.first)} to ${clock(track.last)}`),
    select,
  );
}

window.addEventListener("hashchange", route);
route();

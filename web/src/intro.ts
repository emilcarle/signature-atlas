import { Deck, OrthographicView } from "@deck.gl/core";
import { type App, clamp01, clock, easeInOut } from "./app";
import type { CloudData } from "./cloudLayers";
import { getElement, restartAnimation } from "./feedback";
import {
  findMapPlaces,
  getScreenSize,
  type IntroPixels,
  loadIntroPixels,
} from "./introData";
import { buildIntroData, introLayers } from "./introLayer";
import { setSliderPosition } from "./search";
import { addClass } from "./selected";
import {
  INTRO_BALL_HEIGHT_SHARE,
  INTRO_BALL_RADIUS_SHARES,
  INTRO_CYCLE_S,
  INTRO_GROW_FROM,
  INTRO_GROW_S,
  INTRO_HIT_MARGIN_PX,
  INTRO_HOVER_EASE_RATE,
  INTRO_LABEL_GAP_PX,
  INTRO_LABEL_MARGIN_PX,
  INTRO_LABEL_RISE_PX,
  INTRO_LEAVE_S,
  INTRO_LEAVE_START_S,
  INTRO_LINE_AMPLITUDE_SHARE,
  INTRO_LINE_DELAY_S,
  INTRO_LINE_DOCK_S,
  INTRO_LINE_DOCK_START_S,
  INTRO_LINE_FADE_IN_S,
  INTRO_LINE_FADE_OUT_S,
  INTRO_LINE_WIDTH_SHARE,
  INTRO_MAP_START_S,
  INTRO_MORPH_S,
  INTRO_NAME_SIZES_PX,
  INTRO_PANELS_START_S,
  INTRO_SPIN_STOP_S,
  INTRO_TITLE_FADE_S,
  INTRO_TITLE_GAP_SHARE,
  INTRO_TITLE_S,
  INTRO_TITLE_START_S,
  INTRO_TURNS_PER_S,
} from "./settings";
import { writeSmoothPath } from "./signature";
import { introShare } from "./text";

/** Where the ball sits on the screen, in CSS pixels. */
type Ball = { x: number; y: number; radius: number };

/** Where a signature line runs: its left end, its zero height, its width and amplitude. */
type LineBox = { x: number; y: number; width: number; amplitude: number };

/** A running intro, all times in seconds of clock(). */
type Intro = {
  app: App;
  pixels: IntroPixels;
  deck: Deck<OrthographicView>;
  data: CloudData;
  ball: Ball;
  line: LineBox;
  // Where the line ends up in the toolbar's Search signature button
  dock: LineBox;
  current: number;
  previous: number;
  switchedAt: number;
  // When the current signature began to count toward the next switch
  shownSince: number;
  startedAt: number;
  lastFrame: number;
  yaw: number;
  hover: boolean;
  hoverGlow: number;
  enteredAt: number | null;
  mapPixelSize: number;
  leftAt: number | null;
  frame: number;
};

let running: Intro | null = null;

/** Tell whether the intro is still on the page. */
function isShown(): boolean {
  return document.body.dataset.intro !== undefined;
}

/** Return the ball's place for a window of this size. */
function getBall(width: number, height: number): Ball {
  return {
    x: width / 2,
    y: height * INTRO_BALL_HEIGHT_SHARE,
    radius: Math.min(
      width * INTRO_BALL_RADIUS_SHARES[0],
      height * INTRO_BALL_RADIUS_SHARES[1],
    ),
  };
}

/** Return the box of the signature line that crosses the ball. */
function getLineBox(ball: Ball): LineBox {
  const width = INTRO_LINE_WIDTH_SHARE * ball.radius;
  return {
    x: ball.x - width / 2,
    y: ball.y,
    width,
    amplitude: INTRO_LINE_AMPLITUDE_SHARE * ball.radius,
  };
}

/**
 * Return an element's box as it is once the interface has come in.
 *
 * The interface comes in for the measurement without its transitions and goes back.
 */
function measureLanded(element: Element): DOMRect {
  const { body } = document;
  const state = body.dataset.intro;
  body.classList.add("intro-measuring");
  body.dataset.intro = "entering";
  const box = element.getBoundingClientRect();
  body.dataset.intro = state;
  // A layout pass applies the earlier state before the transitions return
  void body.offsetWidth;
  body.classList.remove("intro-measuring");
  return box;
}

/** Place the title below where the ball is, before and after the ball has loaded. */
function placeTitle(): void {
  const ball = getBall(window.innerWidth, window.innerHeight);
  getElement("intro-title").style.top =
    `${ball.y + ball.radius + INTRO_TITLE_GAP_SHARE * window.innerHeight}px`;
}

/** Shrink the signature's name until it fits between the label's left edge and the margin. */
function fitName(): void {
  const [smallest, largest] = INTRO_NAME_SIZES_PX;
  const name = getElement("intro-name");
  name.style.fontSize = `${largest}px`;
  const box = name.getBoundingClientRect();
  const room = window.innerWidth - INTRO_LABEL_MARGIN_PX - box.left;
  // The name's width grows in proportion to its font size
  name.style.fontSize = `${Math.max(smallest, Math.min(largest, (largest * room) / box.width))}px`;
}

/** Place the ball, the line, its label and its clickable box for the window's size. */
function layOut(intro: Intro): void {
  intro.ball = getBall(window.innerWidth, window.innerHeight);
  intro.line = getLineBox(intro.ball);
  const { ball, line } = intro;
  // The pixels are drawn in CSS pixels from the window's top left corner
  intro.deck.setProps({
    viewState: {
      target: [window.innerWidth / 2, window.innerHeight / 2, 0],
      zoom: 0,
    },
  });
  placeTitle();
  const label = getElement("intro-label");
  label.style.left = `${line.x + line.width + INTRO_LABEL_GAP_PX}px`;
  label.style.top = `${ball.y - INTRO_LABEL_RISE_PX}px`;
  Object.assign(getElement("intro-hit").style, {
    left: `${line.x - INTRO_HIT_MARGIN_PX}px`,
    top: `${line.y - line.amplitude - INTRO_HIT_MARGIN_PX}px`,
    width: `${line.width + 2 * INTRO_HIT_MARGIN_PX}px`,
    height: `${2 * (line.amplitude + INTRO_HIT_MARGIN_PX)}px`,
  });
  fitName();
}

/** Show the current signature's dataset, name and share of the pixels at the line's end. */
function showLabel(intro: Intro): void {
  const signature = intro.pixels.signatures[intro.current];
  getElement("intro-source").textContent = signature.datasetName;
  getElement("intro-name").textContent = signature.name;
  getElement("intro-share").textContent = introShare(signature.litShare);
  fitName();
  for (const id of ["intro-source", "intro-name", "intro-share"]) {
    restartAnimation(getElement(id), "swap");
  }
}

/** Morph the line to another signature, whose pixels then swarm onto it. */
function switchSignature(intro: Intro, next: number, now: number): void {
  intro.previous = intro.current;
  intro.current = next;
  intro.switchedAt = now;
  intro.shownSince = now;
  showLabel(intro);
}

/** Return the line's 64 values at this moment, also halfway through a morph. */
function getLineValues(intro: Intro, now: number): number[] {
  const morph = easeInOut(clamp01((now - intro.switchedAt) / INTRO_MORPH_S));
  const from = intro.pixels.signatures[intro.previous].line;
  return intro.pixels.signatures[intro.current].line.map(
    (value, i) => from[i] + (value - from[i]) * morph,
  );
}

/** Draw the line and its zero line, fading out after the click and back in the toolbar. */
function drawLine(
  intro: Intro,
  values: number[],
  now: number,
  entered: number,
  leave: number,
): void {
  let box = intro.line;
  let opacity = clamp01(
    (now - intro.startedAt - INTRO_LINE_DELAY_S) / INTRO_LINE_FADE_IN_S,
  );
  // After the click the line fades out, then fades in at the Search signature button
  if (entered >= 0) {
    const docked = entered >= INTRO_LINE_FADE_OUT_S;
    box = docked ? intro.dock : intro.line;
    opacity = docked
      ? clamp01((entered - INTRO_LINE_DOCK_START_S) / INTRO_LINE_DOCK_S)
      : 1 - entered / INTRO_LINE_FADE_OUT_S;
    getElement<SVGSVGElement>("intro-line").classList.toggle("docked", docked);
  }
  const path = getElement<SVGPathElement>("intro-path");
  path.setAttribute(
    "d",
    writeSmoothPath(
      values.map((value, i) => [
        box.x + (i / (values.length - 1)) * box.width,
        box.y - value * box.amplitude,
      ]),
    ),
  );
  path.style.opacity = String(opacity * (1 - leave));
  const zero = getElement<SVGPathElement>("intro-zero");
  zero.setAttribute("d", `M${box.x} ${box.y}H${box.x + box.width}`);
  zero.style.opacity = String(opacity);
}

/** Draw one frame of the intro and ask for the next, until the intro has left. */
function drawFrame(intro: Intro): void {
  const now = clock();
  const elapsed = Math.min(now - intro.lastFrame, 0.05);
  intro.lastFrame = now;
  const entered = intro.enteredAt === null ? -1 : now - intro.enteredAt;
  const leave =
    intro.leftAt === null ? 0 : clamp01((now - intro.leftAt) / INTRO_LEAVE_S);
  if (leave >= 1) {
    endIntro();
    return;
  }
  // Hold the current signature while the visitor hovers over its line
  if (intro.hover) {
    intro.shownSince = now;
  }
  if (intro.enteredAt === null && now - intro.shownSince > INTRO_CYCLE_S) {
    switchSignature(
      intro,
      (intro.current + 1) % intro.pixels.signatures.length,
      now,
    );
  }
  // Ease the hover's glow in and out
  intro.hoverGlow +=
    (Number(intro.hover) - intro.hoverGlow) *
    Math.min(1, elapsed * INTRO_HOVER_EASE_RATE);
  // Turn the ball, slowing to a stop after the visitor has entered
  intro.yaw +=
    elapsed *
    INTRO_TURNS_PER_S *
    2 *
    Math.PI *
    (entered < 0 ? 1 : 1 - clamp01(entered / INTRO_SPIN_STOP_S));
  // Grow the ball from part of its size, easing out
  const grow =
    INTRO_GROW_FROM +
    (1 - INTRO_GROW_FROM) *
      (1 - (1 - clamp01((now - intro.startedAt) / INTRO_GROW_S)) ** 3);
  const values = getLineValues(intro, now);
  const { ball, line } = intro;
  intro.deck.setProps({
    layers: introLayers(intro.data, {
      ball: [ball.x, ball.y, ball.radius, grow],
      lineBox: [line.x, line.y, line.width, line.amplitude],
      line: Array.from(
        { length: values.length / 4 },
        (_, i) =>
          values.slice(4 * i, 4 * i + 4) as [number, number, number, number],
      ),
      time: now - intro.startedAt,
      yaw: intro.yaw,
      switchTime: intro.switchedAt - intro.startedAt,
      hover: intro.hoverGlow,
      entered,
      mapPixelSize: intro.mapPixelSize,
      leave,
      current: intro.current,
      previous: intro.previous,
    }),
  });
  drawLine(intro, values, now, entered, leave);
  intro.frame = requestAnimationFrame(() => drawFrame(intro));
}

/** Shrink the big title into the toolbar's title, then hand over to the toolbar's. */
function flyTitle(): void {
  const heading = getElement("intro-heading");
  const target = getElement("atlas-title");
  target.classList.add("pending");
  const from = heading.getBoundingClientRect();
  const to = measureLanded(target);
  const flight = heading.animate(
    [
      { transform: "none" },
      {
        transform: `translate(${to.left - from.left}px, ${to.top - from.top}px) scale(${to.width / from.width})`,
      },
    ],
    {
      duration: INTRO_TITLE_S * 1000,
      delay: INTRO_TITLE_START_S * 1000,
      easing: "cubic-bezier(0.6, 0, 0.2, 1)",
      fill: "forwards",
    },
  );
  flight.finished.then(() => {
    target.classList.remove("pending");
    heading.animate([{ opacity: 1 }, { opacity: 0 }], {
      duration: INTRO_TITLE_FADE_S * 1000,
      fill: "forwards",
    });
  });
}

/** Search for a signature, with the slider where the search best matches its map. */
async function searchSignature(app: App, key: string): Promise<void> {
  await addClass(app, key);
  const mark = app.search?.table.marks.find((found) => found.key === key);
  if (mark) {
    setSliderPosition(app, mark.position);
    app.onChange();
  }
}

/**
 * Enter the app with the current signature as the search.
 *
 * The pixels fly to their places on the map, the title into the toolbar and the panels
 * come in. The intro leaves once the search has answered and the map has faded in.
 */
function enter(intro: Intro): void {
  const { app } = intro;
  const viewport = app.scene.makeViewport(app.scene.getCamera());
  if (!viewport) {
    endIntro();
    return;
  }
  intro.enteredAt = clock();
  intro.hover = false;
  const root = getElement("intro");
  root.classList.remove("hovering");
  root.classList.add("entering");
  // Each pixel flies to where the map shows it at the starting view
  intro.data = buildIntroData(
    intro.pixels,
    findMapPlaces(intro.pixels.positions, viewport),
  );
  intro.mapPixelSize = getScreenSize(viewport, intro.pixels.pixelSize);
  const preview = measureLanded(getElement("signature-preview"));
  intro.dock = {
    x: preview.left,
    y: preview.top + preview.height / 2,
    width: preview.width,
    amplitude: preview.height / 2 - 1,
  };
  flyTitle();
  const searched = searchSignature(
    app,
    intro.pixels.signatures[intro.current].key,
  );
  // Steps after the click happen only while the intro is still on the page
  window.setTimeout(() => {
    if (running === intro) {
      document.body.dataset.intro = "entering";
    }
  }, INTRO_PANELS_START_S * 1000);
  window.setTimeout(() => {
    if (running === intro) {
      getElement("intro-backdrop").classList.add("lifted");
    }
  }, INTRO_MAP_START_S * 1000);
  const landed = new Promise((resolve) =>
    window.setTimeout(resolve, INTRO_LEAVE_START_S * 1000),
  );
  Promise.all([searched, landed]).then(() => {
    intro.leftAt = clock();
  });
}

/** Take the intro off the page and show the app as it is. */
function endIntro(): void {
  if (running) {
    cancelAnimationFrame(running.frame);
    running.deck.finalize();
    running = null;
  }
  for (const id of ["intro-backdrop", "intro-pixels", "intro"]) {
    document.getElementById(id)?.remove();
  }
  // The toolbar's title shows again if the visitor skipped the title's flight
  document.getElementById("atlas-title")?.classList.remove("pending");
  delete document.body.dataset.intro;
}

/**
 * Show the intro's title on the black page, or remove the intro if it does not show.
 *
 * The intro does not show on small screens or for visitors who ask for reduced motion.
 * Escape skips it at any time.
 */
export function initIntro(isSmallScreen: boolean): void {
  if (
    isSmallScreen ||
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  ) {
    endIntro();
    return;
  }
  placeTitle();
  const onResize = () => {
    if (!isShown()) {
      window.removeEventListener("resize", onResize);
    } else if (running && running.enteredAt === null) {
      layOut(running);
    } else if (!running) {
      placeTitle();
    }
  };
  window.addEventListener("resize", onResize);
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && isShown()) {
      endIntro();
    }
  });
}

/**
 * Load the intro's pixels and start the ball turning, while the app waits beneath.
 *
 * The app shows at once if the intro is gone or its pixels fail to load.
 */
export async function startIntro(app: App): Promise<void> {
  if (!isShown()) {
    return;
  }
  let pixels: IntroPixels;
  try {
    pixels = await loadIntroPixels(app);
  } catch {
    endIntro();
    return;
  }
  // The visitor may have skipped the intro while its pixels loaded
  if (!isShown() || pixels.signatures.length === 0) {
    endIntro();
    return;
  }
  const now = clock();
  const intro: Intro = {
    app,
    pixels,
    deck: new Deck({
      canvas: getElement<HTMLCanvasElement>("intro-pixels"),
      views: new OrthographicView({ flipY: true }),
      controller: false,
    }),
    data: buildIntroData(pixels, new Float32Array(2 * pixels.count)),
    ball: getBall(window.innerWidth, window.innerHeight),
    line: getLineBox(getBall(window.innerWidth, window.innerHeight)),
    dock: getLineBox(getBall(window.innerWidth, window.innerHeight)),
    current: 0,
    previous: 0,
    switchedAt: now,
    shownSince: now,
    startedAt: now,
    lastFrame: now,
    yaw: 0,
    hover: false,
    hoverGlow: 0,
    enteredAt: null,
    mapPixelSize: 1,
    leftAt: null,
    frame: 0,
  };
  running = intro;
  layOut(intro);
  showLabel(intro);
  const hit = getElement("intro-hit");
  const root = getElement("intro");
  hit.hidden = false;
  hit.addEventListener("pointerenter", () => {
    intro.hover = intro.enteredAt === null;
    root.classList.toggle("hovering", intro.hover);
  });
  hit.addEventListener("pointerleave", () => {
    intro.hover = false;
    root.classList.remove("hovering");
  });
  hit.addEventListener("click", () => enter(intro), { once: true });
  intro.frame = requestAnimationFrame(() => drawFrame(intro));
}

import type { App, Search } from "./app";
import { clamp01, easeInOut, getLabelClass, getSetName } from "./app";
import {
  createElement,
  getElement,
  needsRebuild,
  restartAnimation,
} from "./feedback";
import { setSliderPosition } from "./search";
import {
  BREAK_FLASH_STAGGER_MS,
  CLICK_MAX_MOVE_PX,
  SLIDER_COARSE_STEP,
  SLIDER_GLIDE_MS,
} from "./settings";
import {
  formatPosition,
  getOffsetPosition,
  getPositionPercent,
  getSliderOffset,
  listSliderMarks,
  listSliderTicks,
} from "./slider";
import { signatureName } from "./text";

const THUMB_PX = 16;

let glideFrame = 0;
let flashedSearch: Search | null = null;

function glideTo(app: App, target: number): void {
  cancelAnimationFrame(glideFrame);
  const from = app.sliderPosition;
  const start = performance.now();
  const step = () => {
    const t = easeInOut(clamp01((performance.now() - start) / SLIDER_GLIDE_MS));
    setSliderPosition(app, from + (target - from) * t);
    showThresholdSlider(app);
    if (t < 1) {
      glideFrame = requestAnimationFrame(step);
    }
  };
  step();
}

function move(app: App, position: number): void {
  cancelAnimationFrame(glideFrame);
  setSliderPosition(app, position);
  showThresholdSlider(app);
}

export function initThresholdSlider(app: App): void {
  const track = getElement("slider-track");
  const thumb = getElement("slider-thumb");
  const slider = getElement("slider");
  getElement("slider-ticks").replaceChildren(
    ...listSliderTicks().map((tick) => {
      const label = createElement("span", "", tick.text);
      label.style.setProperty("--offset", String(tick.offset));
      return label;
    }),
  );
  track.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) {
      return;
    }
    track.setPointerCapture(event.pointerId);
    track.focus();
    const bounds = track.getBoundingClientRect();
    const getOffset = (x: number) =>
      clamp01((x - bounds.left - THUMB_PX / 2) / (bounds.width - THUMB_PX));
    const onThumb = event.target === thumb;
    const grab = onThumb
      ? getOffset(event.clientX) - getSliderOffset(app.sliderPosition)
      : 0;
    let dragging = false;
    slider.dataset.dragging = "true";
    if (!onThumb) {
      glideTo(app, getOffsetPosition(getOffset(event.clientX)));
    }
    const onMove = (moveEvent: PointerEvent) => {
      dragging ||=
        Math.abs(moveEvent.clientX - event.clientX) >= CLICK_MAX_MOVE_PX;
      if (dragging) {
        move(
          app,
          getOffsetPosition(clamp01(getOffset(moveEvent.clientX) - grab)),
        );
      }
    };
    const onUp = () => {
      slider.dataset.dragging = "false";
      track.removeEventListener("pointermove", onMove);
      track.removeEventListener("pointerup", onUp);
      track.removeEventListener("pointercancel", onUp);
    };
    track.addEventListener("pointermove", onMove);
    track.addEventListener("pointerup", onUp);
    track.addEventListener("pointercancel", onUp);
  });
  track.addEventListener("keydown", (event) => {
    const step = event.shiftKey ? SLIDER_COARSE_STEP : 1;
    const change =
      event.key === "ArrowLeft" || event.key === "ArrowUp"
        ? step
        : event.key === "ArrowRight" || event.key === "ArrowDown"
          ? -step
          : 0;
    if (change !== 0) {
      event.preventDefault();
      move(app, app.sliderPosition + change);
    }
  });
}

function showMarks(app: App): void {
  const classNames = new Map(
    [...app.classesByKey].map(([key, labelClass]) => [
      key,
      signatureName(getSetName(app, getLabelClass(app, key)), labelClass.name),
    ]),
  );
  const marks = listSliderMarks(
    app.search?.table ?? null,
    app.activeClasses,
    new Set(app.classes.map(({ key }) => key)),
    classNames,
  );
  // A new search flashes its marks, even when they stay the same
  const changed = needsRebuild(getElement("slider-marks"), marks);
  const flash = app.search !== null && app.search !== flashedSearch;
  if (!changed && !flash) {
    return;
  }
  flashedSearch = app.search;
  const elements = marks.map((mark) => {
    const element = createElement("div", "has-tip");
    element.style.setProperty("--offset", String(mark.offset));
    const ring = createElement("span", "ring");
    const button = createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", mark.text);
    button.addEventListener("click", () => {
      restartAnimation(ring, "pinged");
      glideTo(app, mark.position);
    });
    element.append(ring, button, createElement("span", "tip up", mark.text));
    return element;
  });
  getElement("slider-marks").replaceChildren(...elements);
  if (flash && elements.length > 0) {
    restartAnimation(getElement("slider"), "flashed");
    elements.forEach((element, i) => {
      window.setTimeout(() => {
        const ring = element.querySelector<HTMLElement>(".ring");
        if (ring) {
          restartAnimation(ring, "pinged");
        }
        restartAnimation(element, "popped");
      }, i * BREAK_FLASH_STAGGER_MS);
    });
  }
}

export function showThresholdSlider(app: App): void {
  const position = app.sliderPosition;
  const text = formatPosition(position);
  const track = getElement("slider-track");
  getElement("threshold").dataset.searched = String(app.search !== null);
  getElement("slider").style.setProperty(
    "--offset",
    String(getSliderOffset(position)),
  );
  track.setAttribute("aria-valuenow", getPositionPercent(position).toFixed(1));
  track.setAttribute("aria-valuetext", text);
  getElement("slider-value").textContent = text;
  showMarks(app);
}

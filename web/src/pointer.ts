import {
  type App,
  animate,
  animatePointer,
  isOnMap,
  isSettledCloud,
  type Tool,
} from "./app";
import { findPointCell } from "./cloudView";
import { showRipple } from "./feedback";
import { inspectCloudPoint, inspectMapPoint } from "./inspect";
import { findMapCell, isNearFirstVertex } from "./map";
import { getMapPoint, type PointerHandlers, setDragMode } from "./scene";
import { closeDraft, toggleCell } from "./selected";
import {
  CLICK_MAX_MOVE_PX,
  INSPECT_CURSOR,
  PIXEL_CURSOR,
  POLYGON_CLOSE_PX,
  POLYGON_CURSOR,
} from "./settings";

/** Close the tooltip, as a click beside the area or the cloud's points does. */
function dismissTooltip(app: App): void {
  if (app.inspection) {
    app.inspection = null;
    app.onChange();
  }
}

let lastControls = "";

export function applyControls(app: App): void {
  const replacing = app.transition?.kind === "replace";
  const mode =
    app.transition && !replacing ? "off" : app.cloud ? "orbit" : "pan";
  const cursor =
    mode === "off"
      ? "default"
      : mode === "orbit"
        ? app.hoveredPoint >= 0 || app.hoveredClass
          ? app.tool === "pixel" && !app.hoveredClass
            ? PIXEL_CURSOR
            : INSPECT_CURSOR
          : "grab"
        : app.tool === "polygon"
          ? isNearFirstVertex(app)
            ? "pointer"
            : POLYGON_CURSOR
          : app.tool === "pixel"
            ? PIXEL_CURSOR
            : INSPECT_CURSOR;
  const controls = `${mode} ${cursor}`;
  if (controls !== lastControls) {
    lastControls = controls;
    setDragMode(app.scene.deck, mode, cursor);
  }
}

export function setTool(app: App, tool: Tool): void {
  if (tool === "polygon" && app.view === "cloud") {
    return;
  }
  app.tool = tool;
  if (tool !== "polygon") {
    app.draft = null;
  }
  if (tool !== "inspect") {
    app.inspection = null;
  }
  app.onChange();
  animate(app);
}

export function createPointerHandlers(app: App): PointerHandlers {
  return {
    onClick: (info) => {
      if (!app.cloud || app.transition) {
        return;
      }
      // A click beside the points is handled at once on pointerup
      if (info.layer?.id !== "cloud" || info.index < 0) {
        return;
      }
      if (app.tool === "pixel") {
        const cell = findPointCell(app, info.index);
        if (cell) {
          showRipple(info.x, info.y, true);
          toggleCell(app, cell);
        }
        return;
      }
      showRipple(info.x, info.y);
      inspectCloudPoint(app, info.index);
    },
    onHover: (info) => {
      const settled = app.cloud !== null && !app.transition;
      const point = settled && info.layer?.id === "cloud" ? info.index : -1;
      if (point !== app.hoveredPoint) {
        app.hoveredPoint = point;
        applyControls(app);
        app.draw();
      }
    },
  };
}

function toMap(app: App, x: number, y: number): [number, number] | null {
  const viewport = app.map.viewport;
  return viewport ? getMapPoint(viewport, x, y) : null;
}

/** Return whether an element sits in a box that scrolls its overflowing content. */
function isInScrollingBox(element: Element): boolean {
  for (let box: Element | null = element; box; box = box.parentElement) {
    const { overflowY } = getComputedStyle(box);
    if (
      (overflowY === "auto" || overflowY === "scroll") &&
      box.scrollHeight > box.clientHeight
    ) {
      return true;
    }
  }
  return false;
}

export function initPointer(app: App): void {
  const canvas = () => app.scene.deck.getCanvas();
  // A wheel over a panel zooms the scene, unless the panel scrolls or a note or About is open
  window.addEventListener(
    "wheel",
    (event) => {
      const target = event.target;
      const scene = canvas();
      if (
        !scene ||
        !(target instanceof Element) ||
        target === scene ||
        target.closest("dialog, #about, #about-backdrop") ||
        isInScrollingBox(target)
      ) {
        return;
      }
      // Hand the same wheel to the scene, which zooms around the pointer
      event.preventDefault();
      scene.dispatchEvent(new WheelEvent(event.type, event));
    },
    { passive: false },
  );
  window.addEventListener("pointerdown", (event) => {
    if (event.target !== canvas() || event.button !== 0) {
      return;
    }
    app.cloudPress = isSettledCloud(app)
      ? [event.clientX, event.clientY]
      : null;
    if (!isOnMap(app)) {
      return;
    }
    const point = toMap(app, event.clientX, event.clientY);
    if (point) {
      app.press = { screen: [event.clientX, event.clientY], point };
    }
  });
  window.addEventListener("pointermove", (event) => {
    const onCanvas = event.target === canvas();
    app.pointer = onCanvas ? toMap(app, event.clientX, event.clientY) : null;
    app.pointerScreen = onCanvas ? [event.clientX, event.clientY] : null;
    if (isOnMap(app)) {
      applyControls(app);
      animatePointer(app);
    }
  });
  window.addEventListener("pointerup", (event) => {
    // A click on the cloud beside its points and labels closes the tooltip at once
    const cloudClick = app.cloudPress;
    app.cloudPress = null;
    if (
      cloudClick &&
      isSettledCloud(app) &&
      app.hoveredPoint < 0 &&
      !app.hoveredClass &&
      Math.hypot(event.clientX - cloudClick[0], event.clientY - cloudClick[1]) <
        CLICK_MAX_MOVE_PX
    ) {
      dismissTooltip(app);
    }
    const ended = app.press;
    app.press = null;
    if (
      !ended ||
      !isOnMap(app) ||
      Math.hypot(
        event.clientX - ended.screen[0],
        event.clientY - ended.screen[1],
      ) >= CLICK_MAX_MOVE_PX
    ) {
      return;
    }
    if (app.tool === "inspect") {
      if (inspectMapPoint(app, ended.point)) {
        showRipple(event.clientX, event.clientY);
      } else {
        dismissTooltip(app);
      }
      return;
    }
    app.inspection = null;
    if (app.tool === "pixel") {
      const cell = findMapCell(app, ended.point);
      if (cell) {
        showRipple(event.clientX, event.clientY, true);
        toggleCell(app, cell);
      } else {
        app.onChange();
      }
      return;
    }
    const last = app.draft?.at(-1);
    const lastScreen = last && app.map.viewport?.project([last[0], last[1], 0]);
    if (
      isNearFirstVertex(app) ||
      (app.draft &&
        app.draft.length >= 3 &&
        lastScreen &&
        Math.hypot(
          lastScreen[0] - event.clientX,
          lastScreen[1] - event.clientY,
        ) < POLYGON_CLOSE_PX)
    ) {
      showRipple(event.clientX, event.clientY);
      closeDraft(app);
      return;
    }
    showRipple(event.clientX, event.clientY, true);
    app.draft = [...(app.draft ?? []), ended.point];
    app.onChange();
    animate(app);
  });
  window.addEventListener("keydown", (event) => {
    if (event.target instanceof HTMLInputElement) {
      return;
    }
    const draft = app.draft;
    if (event.key === "Escape" && !draft && app.inspection) {
      app.inspection = null;
      app.onChange();
      return;
    }
    if (!draft) {
      return;
    }
    if (event.key === "Enter") {
      closeDraft(app);
    } else if (event.key === "Escape" || event.key === "Backspace") {
      app.draft =
        event.key === "Backspace" && draft.length > 1
          ? draft.slice(0, -1)
          : null;
      app.onChange();
      animate(app);
    }
  });
}

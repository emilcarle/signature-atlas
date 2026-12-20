import type { CloudLabel } from "./cloudView";
import type { MapLabel } from "./map";
import {
  MARQUEE_PAUSE_S,
  MARQUEE_SPEED_PX_S,
  type Rgb,
  TOAST_DURATION_MS,
  UI_MIN_SCALE,
  UI_REFERENCE_HEIGHT_PX,
  UI_REFERENCE_WIDTH_PX,
} from "./settings";
import { TEXT } from "./text";

let uiScale = 1;

/** Scale the interface with the window, so it covers the same share of any screen. */
export function initUiScale(): void {
  const apply = () => {
    uiScale = Math.max(
      UI_MIN_SCALE,
      Math.min(
        window.innerWidth / UI_REFERENCE_WIDTH_PX,
        window.innerHeight / UI_REFERENCE_HEIGHT_PX,
      ),
    );
    document.documentElement.style.setProperty("--ui-scale", String(uiScale));
  };
  apply();
  window.addEventListener("resize", apply);
}

/** Convert a distance on the screen into the scaled interface's own pixels. */
export function toUiPixels(screenPixels: number): number {
  return screenPixels / uiScale;
}

export function getElement<T extends Element = HTMLElement>(id: string): T {
  // The page's SVG elements have ids too, so the element is any element
  const element: Element | null = document.getElementById(id);
  if (!element) {
    throw new Error(id);
  }
  return element as T;
}

export function createElement<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = "",
  text = "",
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

// The content that each rebuilt element shows, as a key, so it is not rebuilt unchanged
const shownContent = new WeakMap<Element, string>();

/**
 * Tell whether an element has to be rebuilt to show some content, and remember the
 * content as shown.
 *
 * Args:
 *   element: The element whose children show the content.
 *   content: What the element shows, as a value that JSON can write.
 */
export function needsRebuild(element: Element, content: unknown): boolean {
  const key = JSON.stringify(content);
  if (shownContent.get(element) === key) {
    return false;
  }
  shownContent.set(element, key);
  return true;
}

export function toCssColor([red, green, blue]: Rgb): string {
  return `rgb(${red} ${green} ${blue})`;
}

type TextKey = {
  [Key in keyof typeof TEXT]: (typeof TEXT)[Key] extends string ? Key : never;
}[keyof typeof TEXT];

export function fillText(): void {
  document.title = TEXT.pageTitle;
  for (const element of document.querySelectorAll<HTMLElement>("[data-text]")) {
    element.textContent = TEXT[element.dataset.text as TextKey];
  }
  for (const element of document.querySelectorAll<HTMLElement>("[data-html]")) {
    element.innerHTML = TEXT[element.dataset.html as TextKey];
  }
  for (const element of document.querySelectorAll<HTMLElement>(
    "[data-label]",
  )) {
    element.setAttribute("aria-label", TEXT[element.dataset.label as TextKey]);
  }
}

export function restartAnimation(
  element: HTMLElement,
  className: string,
): void {
  element.classList.remove(className);
  void element.offsetWidth;
  element.classList.add(className);
}

export function showPanel(panel: HTMLElement, shown: boolean): void {
  if (shown) {
    panel.classList.remove("leaving");
    panel.hidden = false;
    return;
  }
  if (panel.hidden || panel.classList.contains("leaving")) {
    return;
  }
  panel.classList.add("leaving");
  const hide = () => {
    if (panel.classList.contains("leaving")) {
      panel.hidden = true;
      panel.classList.remove("leaving");
    }
  };
  panel.addEventListener("animationend", hide, { once: true });
  window.setTimeout(hide, 500);
}

/** Open or close a panel from its button, which shows as pressed while the panel is open. */
export function initPanelButton(
  button: HTMLButtonElement,
  panel: HTMLElement,
  onOpen: () => void = () => {},
): void {
  button.addEventListener("click", () => {
    const opening =
      panel.hidden !== false || panel.classList.contains("leaving");
    showPanel(panel, opening);
    if (opening) {
      onOpen();
    }
    button.setAttribute("aria-expanded", String(opening));
    button.setAttribute("aria-pressed", String(opening));
  });
}

/** Stretch a panel above the toolbar across a span of the screen, given in pixels. */
export function spanPanel(
  panel: HTMLElement,
  left: number,
  right: number,
): void {
  panel.style.left = `${toUiPixels(left)}px`;
  panel.style.width = `${toUiPixels(right - left)}px`;
}

/** Build a small button that shows an icon and names its action in a tip. */
export function buildIconButton(
  className: string,
  label: string,
  icon: string,
): HTMLButtonElement {
  const button = createElement("button", className);
  button.type = "button";
  button.setAttribute("aria-label", label);
  button.title = label;
  button.innerHTML = icon;
  return button;
}

export function blink(element: Element | null): void {
  if (element instanceof HTMLElement) {
    restartAnimation(element, "blinked");
  }
}

/** Wrap a text in a marquee that can scroll the text when it is too long for its box. */
export function createMarquee(className: string, text: string): HTMLElement {
  const marquee = createElement("span", `marquee ${className}`);
  marquee.append(createElement("span", "marquee-text", text));
  return marquee;
}

/** Scroll a marquee's text back and forth while it overflows, or stop it. */
export function scrollMarquee(marquee: HTMLElement, scrolling: boolean): void {
  const text = marquee.firstElementChild;
  const overflow =
    text instanceof HTMLElement ? text.scrollWidth - marquee.clientWidth : 0;
  if (!scrolling || overflow <= 0) {
    marquee.classList.remove("scrolling");
    return;
  }
  marquee.style.setProperty("--overflow", `${-overflow}px`);
  marquee.style.setProperty(
    "--scroll-time",
    `${MARQUEE_PAUSE_S + overflow / MARQUEE_SPEED_PX_S}s`,
  );
  marquee.classList.add("scrolling");
}

/** Scroll a marquee while the pointer rests on its trigger. */
export function scrollOnHover(
  trigger: HTMLElement,
  marquee: HTMLElement,
): void {
  trigger.addEventListener("pointerenter", () => scrollMarquee(marquee, true));
  trigger.addEventListener("pointerleave", () => scrollMarquee(marquee, false));
}

export function initPressFeedback(): void {
  document.addEventListener("pointerdown", (event) => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>(
      "button.icon, .panel-body button",
    );
    if (!button || button.disabled) {
      return;
    }
    const bounds = button.getBoundingClientRect();
    const ring = createElement("span", "press");
    ring.style.left = `${toUiPixels(event.clientX - bounds.left)}px`;
    ring.style.top = `${toUiPixels(event.clientY - bounds.top)}px`;
    button.append(ring);
    ring.addEventListener("animationend", () => ring.remove());
    window.setTimeout(() => ring.remove(), 1000);
  });
}

let toastTimer: number | undefined;

export function showToast(text: string): void {
  const toast = getElement("toast");
  toast.textContent = text;
  showPanel(toast, true);
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(
    () => showPanel(toast, false),
    TOAST_DURATION_MS,
  );
}

export function showRipple(x: number, y: number, small = false): void {
  const ripple = createElement("span", small ? "ripple small" : "ripple");
  ripple.style.left = `${toUiPixels(x)}px`;
  ripple.style.top = `${toUiPixels(y)}px`;
  getElement("map-overlay").append(ripple);
  ripple.addEventListener("animationend", () => ripple.remove());
  window.setTimeout(() => ripple.remove(), 1000);
}

export function showMapLabels(labels: MapLabel[]): void {
  const overlay = getElement("map-overlay");
  const existing = [...overlay.querySelectorAll<HTMLElement>(".map-label")];
  existing.forEach((element, i) => {
    if (labels[i]?.text !== element.dataset.text) {
      element.remove();
    }
  });
  labels.forEach((label, i) => {
    let element = overlay.querySelector<HTMLElement>(
      `.map-label[data-index="${i}"]`,
    );
    if (!element) {
      element = createElement("div", "map-label");
      element.dataset.index = String(i);
      element.dataset.text = label.text;
      element.innerHTML =
        '<svg viewBox="0 0 116 52"><path d="M112 48L78 12H0" /><circle cx="112" cy="48" r="2.5" fill="#fff" stroke="none" /></svg>';
      element.append(createElement("span", "", label.text));
      overlay.append(element);
    }
    element.style.left = `${toUiPixels(label.x)}px`;
    element.style.top = `${toUiPixels(label.y)}px`;
  });
}

export function showCloudLabels(
  labels: CloudLabel[],
  hoveredKey: string | null,
  onHover: (key: string | null) => void,
  onPick: (key: string) => void,
): void {
  const overlay = getElement("map-overlay");
  const keys = new Set(labels.map(({ key }) => key));
  for (const element of overlay.querySelectorAll<HTMLElement>(".cloud-label")) {
    if (!keys.has(element.dataset.key ?? "")) {
      element.remove();
    }
  }
  for (const label of labels) {
    let element = overlay.querySelector<HTMLElement>(
      `.cloud-label[data-key="${label.key}"]`,
    );
    if (!element) {
      element = createElement("button", "cloud-label");
      element.append(
        createElement("span", "label-set", label.setName),
        createElement("span", "", label.text),
      );
      element.dataset.key = label.key;
      element.addEventListener("pointerenter", () => onHover(label.key));
      element.addEventListener("pointerleave", () => onHover(null));
      element.addEventListener("click", () => {
        restartAnimation(element as HTMLElement, "picked");
        onPick(label.key);
      });
      overlay.append(element);
    }
    element.style.left = `${toUiPixels(label.x)}px`;
    element.style.top = `${toUiPixels(label.y)}px`;
    element.style.setProperty("--color", toCssColor(label.color));
    element.style.fontSize = `${label.size}px`;
    element.style.zIndex = String(label.layer);
    element.dataset.dimmed = String(label.dimmed);
    element.dataset.hovered = String(label.key === hoveredKey);
  }
}

export function showLoading(loading: boolean): void {
  getElement("dock").dataset.loading = String(loading);
}

export function showSmallScreenNote(): void {
  const note = getElement<HTMLDialogElement>("small-screen");
  document.body.dataset.smallScreen = "true";
  getElement("small-screen-continue").addEventListener("click", () =>
    note.close(),
  );
  note.showModal();
}

export function showUnavailableNote(): void {
  getElement<HTMLDialogElement>("unavailable").showModal();
}

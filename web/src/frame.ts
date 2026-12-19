import type { Layer } from "@deck.gl/core";
import { type App, animate, clamp01, clock, easeInOut, retire } from "./app";
import {
  cloudSceneLayers,
  describeTransition,
  finishTransition,
  flyToCloudClass,
  listCloudLabels,
} from "./cloudView";
import { showCloudLabels, showMapLabels } from "./feedback";
import { listPolygonLabels, mapLayers } from "./map";
import { interpolateCamera } from "./scene";
import { HIGHLIGHT_FADE_S, TRANSITION_FLIGHT_S } from "./settings";
import { placeTooltip } from "./tooltip";

export function draw(app: App): void {
  const now = clock();
  const state = describeTransition(app, now);
  const layers: Layer[] = [];
  if (state.mapOpacity > 0) {
    layers.push(...mapLayers(app, state.mapOpacity, now));
  }
  layers.push(...cloudSceneLayers(app, state, now));
  app.scene.deck.setProps({ layers });
  placeOverlays(app);
}

export function placeOverlays(app: App): void {
  showMapLabels(listPolygonLabels(app));
  showCloudLabels(
    listCloudLabels(app),
    app.hoveredClass,
    (key) => {
      app.hoveredClass = key;
      app.draw();
    },
    (key) => flyToCloudClass(app, key),
  );
  placeTooltip(app);
}

export function tick(app: App): void {
  const now = clock();
  const { transition, flight } = app;
  if (transition || flight) {
    app.scene.markMoving();
  }
  if (transition) {
    const cameraT = easeInOut(
      clamp01((now - transition.cameraStart) / transition.cameraDuration),
    );
    if (transition.kind !== "replace") {
      app.scene.setCamera(
        interpolateCamera(transition.fromCamera, transition.toCamera, cameraT),
      );
    }
    if (
      transition.flightStart !== null &&
      now - transition.flightStart >= TRANSITION_FLIGHT_S &&
      cameraT >= 1
    ) {
      finishTransition(app);
    }
  } else if (flight) {
    const t = easeInOut(clamp01((now - flight.start) / flight.duration));
    app.scene.setCamera(
      t < 1 ? interpolateCamera(flight.from, flight.to, t) : flight.to,
    );
    if (t >= 1) {
      app.flight = null;
    }
  }
  if (app.previous && now - app.fadeStart > HIGHLIGHT_FADE_S) {
    retire(app, app.previous.stage1Texture);
    retire(app, app.previous.stage2Texture);
    app.previous = null;
  }
  const freed = app.retired;
  app.retired = [];
  draw(app);
  for (const texture of freed) {
    texture.destroy();
  }
  if (
    app.transition ||
    app.flight ||
    app.previous ||
    now < app.map.fadesUntil ||
    app.retired.length > 0
  ) {
    animate(app);
  } else if (app.map.viewShown) {
    app.codeTiles.evict();
    app.imageryTiles.evict();
  }
}

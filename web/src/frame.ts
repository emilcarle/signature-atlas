import { type App, animate, clamp01, clock, easeInOut, retire } from "./app";
import {
  cloudSceneLayers,
  flyToCloudClass,
  listCloudLabels,
} from "./cloudView";
import { showCloudLabels, showMapLabels } from "./feedback";
import { listPolygonLabels, mapLayers, pointerLayers } from "./map";
import { interpolateCamera } from "./scene";
import { HIGHLIGHT_FADE_S, TRANSITION_FLIGHT_S } from "./settings";
import { placeTooltip } from "./tooltip";
import { describeTransition, finishTransition } from "./transition";

/** Draw the scene from the app's state, with what follows the pointer on top. */
export function draw(app: App): void {
  const now = clock();
  const state = describeTransition(app, now);
  // Keep the map's and the cloud's layers for frames in which only the pointer moves
  app.sceneLayers = [
    ...(state.mapOpacity > 0 ? mapLayers(app, state.mapOpacity, now) : []),
    ...cloudSceneLayers(app, state, now),
  ];
  drawPointer(app);
  placeOverlays(app);
}

/**
 * Draw what follows the pointer over the scene's layers from the last draw.
 *
 * deck.gl skips the layers that it receives again unchanged, so a frame in which only
 * the pointer moved costs little.
 */
export function drawPointer(app: App): void {
  app.scene.deck.setProps({
    layers: [...app.sceneLayers, ...pointerLayers(app)],
  });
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
  // Redraw the whole scene when more than the pointer changed since the last frame
  const sceneChanged = app.sceneChanged;
  app.sceneChanged = false;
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
  // The kept layers may use the textures to be freed, so these frames redraw it all
  if (sceneChanged || freed.length > 0) {
    draw(app);
  } else {
    drawPointer(app);
  }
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

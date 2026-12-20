import "@fontsource/inter-tight/400.css";
import "@fontsource/inter-tight/500.css";
import "@fontsource/inter-tight/600.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@fontsource/jetbrains-mono/600.css";
import "@fontsource/space-grotesk/500.css";
import "@fontsource/space-grotesk/600.css";
import "./style.css";
import { initAbout } from "./about";
import { wakeApi } from "./api";
import {
  type App,
  animate,
  hasSelection,
  isOnMap,
  isSettledCloud,
  retire,
  type Tool,
} from "./app";
import {
  type AtlasHandlers,
  initAtlasPanel,
  showAtlasPanel,
} from "./atlasPanel";
import { TileCache } from "./cache";
import { assignClassSlots } from "./classes";
import {
  areClassOverlaysAvailable,
  freeTileClasses,
  refreshClasses,
} from "./classOverlay";
import { createPositionTexture } from "./cloud";
import { createClassTexture, createScoreTexture } from "./codes";
import {
  fillText,
  getElement,
  initPressFeedback,
  initUiScale,
  showLoading,
  showSmallScreenNote,
  showToast,
  showUnavailableNote,
} from "./feedback";
import { draw, placeOverlays, tick } from "./frame";
import {
  chooseBackdropZoom,
  createProjection,
  findImageryTiles,
  type ImageryTile,
} from "./imagery";
import { inspectPart } from "./inspect";
import { initIntro, startIntro } from "./intro";
import { showTile, showViewport } from "./map";
import { initPanels, showPanels } from "./panels";
import {
  applyControls,
  createPointerHandlers,
  initPointer,
  setTool,
} from "./pointer";
import {
  fetchReleaseLabels,
  fetchReleaseMetadata,
  getClassesByKey,
  getSetNames,
  type ReleaseLabels,
  type ReleaseMetadata,
} from "./release";
import { createScene, type PointerHandlers, sceneBounds } from "./scene";
import {
  addClass,
  clearCells,
  clearClasses,
  clearPolygons,
  clearSelection,
  removeClass,
  removePolygon,
  toggleActiveClass,
  toggleLabelSet,
  zoomToCells,
  zoomToPolygon,
} from "./selected";
import {
  AREA_ID,
  CLASS_OVERLAYS,
  CLOUD_AXIS_FONT,
  CLOUD_AXIS_LABEL_SIZE_PX,
  CLOUD_HALF_WIDTH_SHARE,
  DEFAULT_LABEL_SET,
  DEFAULT_SLIDER_POSITION,
  MAX_CACHED_IMAGERY_TILES,
  MAX_CACHED_TILES,
  NO_CLASS,
  type Overlay,
  SMALL_SCREEN_WIDTH_PX,
} from "./settings";
import {
  initSignaturePanel,
  type SignatureHandlers,
  showSignature,
} from "./signaturePanel";
import { TEXT } from "./text";
import { initThresholdSlider, showThresholdSlider } from "./thresholdSlider";
import { type CodeTile, getTileKey } from "./tiles";
import { initTooltip, showTooltip } from "./tooltip";
import { pickView, prepareCloudPoints } from "./transition";

function showTools(app: App): void {
  for (const button of document.querySelectorAll<HTMLButtonElement>(
    "#tools [data-tool]",
  )) {
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.tool === app.tool),
    );
  }
  getElement<HTMLButtonElement>("tool-polygon").disabled = app.view === "cloud";
  document.body.dataset.idle = String(!hasSelection(app) && !app.draft);
}

/** Show an overlay, unless it is a class overlay that is not available. */
function setOverlay(app: App, overlay: Overlay): void {
  const isClassOverlay = CLASS_OVERLAYS.includes(overlay);
  if (isClassOverlay && !areClassOverlaysAvailable(app)) {
    return;
  }
  app.overlay = overlay;
  // Remember the last overlay that needs no classes, to fall back to it
  if (!isClassOverlay) {
    app.fallbackOverlay = overlay;
  }
  refreshClasses(app);
  app.onChange();
  animate(app);
}

function createApp(metadata: ReleaseMetadata, labels: ReleaseLabels): App {
  const projection = createProjection(metadata);
  const rasterBounds = sceneBounds(metadata);
  const backdropZoom = chooseBackdropZoom(projection, rasterBounds);
  let app: App;
  const handlers: PointerHandlers = {
    onClick: (info) => pointerHandlers.onClick(info),
    onHover: (info) => pointerHandlers.onHover(info),
  };
  const scene = createScene(
    rasterBounds,
    (device) => {
      app.gpu = {
        device,
        neutralStage1: createScoreTexture(
          device,
          new Uint16Array(metadata.stage1_codes),
        ),
        neutralStage2: createScoreTexture(
          device,
          new Uint16Array(metadata.stage2_codes),
        ),
        emptyClasses: createClassTexture(
          device,
          Uint8Array.from([NO_CLASS, 0]),
          1,
          1,
        ),
        emptyPositions: createPositionTexture(device, new Float32Array(3)),
      };
    },
    handlers,
    (viewport) => {
      if (isOnMap(app)) {
        showViewport(app, viewport);
      } else if (isSettledCloud(app)) {
        placeOverlays(app);
      }
    },
    () => app.draw(),
  );
  const onError = (error: unknown) =>
    showToast(error instanceof Error ? error.message : String(error));
  // The default label set's classes start active
  const activeClasses = labels.classes.filter(
    ({ label_set }) => label_set === DEFAULT_LABEL_SET,
  );
  app = {
    metadata,
    labels,
    classesByKey: getClassesByKey(labels),
    setNames: getSetNames(labels),
    projection,
    rasterBounds,
    coarsestLevel: metadata.tiles.length - 1,
    releaseTiles: new Set(
      metadata.tiles.flatMap((tiles, level) =>
        tiles.map(([col, row]) => getTileKey(level, col, row)),
      ),
    ),
    backdropZoom,
    backdropTiles: findImageryTiles(
      projection,
      rasterBounds,
      rasterBounds,
      backdropZoom,
    ),
    cloudHalfWidth:
      ((metadata.width * metadata.pixel_size_m) / 2) * CLOUD_HALF_WIDTH_SHARE,
    scene,
    gpu: null,
    codeTiles: new TileCache<CodeTile>(
      MAX_CACHED_TILES,
      (tile) => showTile(app, tile),
      onError,
      (tile) => {
        retire(app, tile.texture);
        freeTileClasses(app, tile);
      },
    ),
    imageryTiles: new TileCache<ImageryTile>(
      MAX_CACHED_IMAGERY_TILES,
      (tile) => showTile(app, tile),
      onError,
      (tile) => retire(app, tile.texture),
    ),
    map: {
      level: 0,
      neededCodeTiles: [],
      emptyTiles: [],
      imageryZoom: 0,
      neededImageryTiles: [],
      view: rasterBounds,
      viewport: null,
      loadTimer: undefined,
      revealTimer: undefined,
      fadesUntil: 0,
      waitingTiles: new Set(),
      viewShown: true,
    },
    overlay: "trueColour",
    fallbackOverlay: "trueColour",
    view: "map",
    tool: "inspect",
    polygons: [],
    cells: [],
    classes: [],
    activeClasses: new Set(activeClasses.map(({ key }) => key)),
    classSlots: assignClassSlots(new Map(), activeClasses),
    classTables: null,
    latestClassTables: 0,
    tileClasses: new Map(),
    latestTileClasses: 0,
    draft: null,
    pointer: null,
    pointerScreen: null,
    press: null,
    cloudPress: null,
    search: null,
    previous: null,
    fadeStart: Number.NEGATIVE_INFINITY,
    latestSearch: 0,
    loading: null,
    sliderPosition: DEFAULT_SLIDER_POSITION,
    cloud: null,
    transition: null,
    pendingView: null,
    mapCamera: null,
    latestCloud: 0,
    preparedPoints: null,
    hoveredPoint: -1,
    hoveredClass: null,
    flight: null,
    inspection: null,
    latestInspection: 0,
    retired: [],
    sceneLayers: [],
    sceneChanged: true,
    frame: 0,
    onFrame: () => tick(app),
    draw: () => draw(app),
    onChange: () => {},
    onError,
  };
  const pointerHandlers = createPointerHandlers(app);
  return app;
}

async function main(): Promise<void> {
  initUiScale();
  fillText();
  wakeApi();
  const isSmallScreen = window.matchMedia(
    `(width < ${SMALL_SCREEN_WIDTH_PX}px), not (any-pointer: fine)`,
  ).matches;
  if (isSmallScreen) {
    showSmallScreenNote();
  }
  initIntro(isSmallScreen);
  let release: [ReleaseMetadata, ReleaseLabels];
  try {
    // Load the release while the font of the cloud's axis labels loads
    [release] = await Promise.all([
      Promise.all([fetchReleaseMetadata(AREA_ID), fetchReleaseLabels(AREA_ID)]),
      document.fonts.load(`${CLOUD_AXIS_LABEL_SIZE_PX}px ${CLOUD_AXIS_FONT}`),
    ]);
  } catch {
    showUnavailableNote();
    return;
  }
  const [metadata, labels] = release;
  initAbout(labels.label_sets);
  const app = createApp(metadata, labels);
  const signatureHandlers: SignatureHandlers = {
    onZoomPolygon: (index) => zoomToPolygon(app, index),
    onRemovePolygon: (index) => removePolygon(app, index),
    onClearPolygons: () => clearPolygons(app),
    onZoomCells: () => zoomToCells(app),
    onClearCells: () => clearCells(app),
    onRemoveClass: (key) => removeClass(app, key),
    onClearClasses: () => clearClasses(app),
    onInspect: (target, screen) => inspectPart(app, target, { screen }),
  };
  const atlasHandlers: AtlasHandlers = {
    onToggleSignature: (key) => toggleActiveClass(app, key),
    onToggleDataset: (datasetId) => toggleLabelSet(app, datasetId),
    onAddSignature: (key) => {
      addClass(app, key);
    },
    onInspectSignature: (key, screen) =>
      inspectPart(app, { kind: "class", key }, { screen }),
  };
  app.onChange = () => {
    showLoading(app.loading !== null);
    showTools(app);
    showPanels(app);
    showAtlasPanel(app);
    showSignature(app, signatureHandlers);
    showThresholdSlider(app);
    showTooltip(app);
    applyControls(app);
  };
  initPressFeedback();
  initPointer(app);
  initAtlasPanel(app, atlasHandlers);
  initSignaturePanel();
  initTooltip(app);
  initThresholdSlider(app);
  initPanels(
    (overlay) => setOverlay(app, overlay),
    (view) => pickView(app, view),
    () => {
      if (isOnMap(app)) {
        prepareCloudPoints(app)?.catch(() => {});
      }
    },
  );
  for (const button of document.querySelectorAll<HTMLButtonElement>(
    "#tools [data-tool]",
  )) {
    button.addEventListener("click", () =>
      setTool(app, button.dataset.tool as Tool),
    );
  }
  getElement("clear").addEventListener("click", () => clearSelection(app));
  app.onChange();
  startIntro(app);
}

main().catch((error: unknown) => showToast(`${TEXT.loadFailed} ${error}`));

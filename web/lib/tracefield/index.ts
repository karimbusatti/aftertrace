export { Compositor, type CompositorOptions } from "./compositor";
export { Field, decayForHalfLife, NO_OVERRIDE } from "./field";
export {
  placeFrame,
  DEFAULT_GRID, MOBILE_MAX_CELLS, measureGrid, measureCellWidth,
  invalidateGridCache, cellAt, type GridMetrics, type GridOptions,
} from "./grid";
export {
  TRACE_RAMP, TRACE_RAMP_SHORT, TRACE_RAMP_EDGE,
  MEDIA_RAMP, MEDIA_RAMP_SHORT, RESIDUE_RAMP, RAMPS, BLANK,
  buildLookup, type Ramp,
} from "./ramp";
export { createRenderer, SinglePreRenderer, RowRenderer, type Renderer } from "./renderer";
export type { Source, SourceContext } from "./sources/types";
export { MediaSource, type MediaSourceOptions } from "./sources/media";
export { PortraitSource, type PortraitSourceOptions, type Polarity } from "./sources/portrait";
export { TextSource, type Label } from "./sources/text";
export { PointerSource, type PointerSourceOptions } from "./sources/pointer";
export { NoiseSource, type NoiseSourceOptions } from "./sources/noise";
export { FeatureSource, type TimelineBucket, type FeatureSourceOptions } from "./sources/feature";
export { TrackerSource, type TrackerState, type TrackerOptions } from "./sources/tracker";

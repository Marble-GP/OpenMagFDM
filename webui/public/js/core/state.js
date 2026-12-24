// Shared application state and the memory budgets of the field data.

// OpenMagFDM Integrated Environment - Main Application

// Field data is retained by byte budget rather than entry count.  The values
// are decoded 2D JavaScript arrays, so the estimate below charges each array
// slot as 8 bytes plus a small per-array overhead.  Keep this as a single
// constant so packaged builds can tune the browser memory budget easily.
const FIELD_CACHE_BUDGET_BYTES = 256 * 1024 * 1024;

export const FIELD_WORKING_MEMORY_BUDGET_BYTES = 384 * 1024 * 1024;

export const FIELD_UNKNOWN_DECODE_RESERVATION_BYTES = 64 * 1024 * 1024;

export const FIELD_CACHE_ARRAY_OVERHEAD_BYTES = 64;

export const AppState = {
    currentTab: 'config',
    configData: null,
    loadedConfigFile: null,
    configLoadGeneration: 0,
    configLoadPending: false,
    configSaving: false,
    runPreparing: false,
    uploadedImage: null,
    uploadedImageFilename: null,  // Uploaded image filename on server
    currentStep: 1,
    totalSteps: 1,
    resultsData: {},
    results: [],  // The saved results: {name, path, steps, config, finished, description}
    gridStack: null,
    aceEditor: null,  // Ace Editor instance
    yamlSchema: null,  // YAML schema for autocomplete
    userId: null,  // User identifier (from cookie)
    animationTimer: null,  // Serialized animation timeout
    animationRunId: 0,     // Invalidates a pending/in-flight animation loop
    isAnimating: false,  // Animation state flag
    analysisConditions: null,  // Analysis conditions from conditions.json
    dataCache: {},       // Decoded field arrays, keyed by resultPath:type:step
    dataMeta: {},        // Per-entry { format, precision }
    dataCacheSizes: {},  // Per-entry estimated retained bytes
    dataCacheLru: new Map(), // Oldest key first; touch by delete+set
    dataCacheBytes: 0,
    dataCacheBudgetBytes: FIELD_CACHE_BUDGET_BYTES,
    fieldLoadGeneration: 0,
    fieldPayloadsInFlight: new Map(), // key -> leased raw decode entry
    fieldPreloadController: null,
    fieldDecodeTail: Promise.resolve(), // serializes memory-heavy TIFF/JSON decoding
    fieldDecodeReservedBytes: 0,
    fieldWorkerReservedBytes: 0,
    fieldPayloadStagingBytes: 0,
    fieldViewPins: new Map(), // AbortSignal -> { fields: Map<cacheKey, bytes> }
    fieldViewPinRefs: new WeakMap(), // decoded array -> { bytes, count }
    fieldViewPinnedBytes: 0,
    lastFieldMeta: null,
    resultLoadGeneration: 0,
    resultLoadController: null,
    dashboardRenderGeneration: 0,
    dashboardRenderQueue: Promise.resolve(),
    dashboardRenderController: null,
    containerRenderTokens: new Map(),
    containerRenderControllers: new Map(),
    filePreviewGeneration: 0,
    filePreviewController: null,
    filePreviewResultPath: '',
    bhRenderGeneration: 0,
    bhRenderController: null,
    bhListGeneration: 0,
    bhListController: null,
    // Polar coordinate transform options
    isPolarCoordinates: false,  // True if current result uses polar coordinates
    polarCartesianTransform: false,  // Apply cartesian transform (arc/donut view)
    polarAspectLocked: true,
    polarFullModel: false,  // Expand to full model
    polarFullModelMultiplier: 1,  // Multiplier for full model (N in 2π/N)
    // Plot zoom state preservation
    plotZoomStates: {},  // { containerId: { xaxis: { range: [min, max] }, yaxis: { range: [min, max] } } }
    // Plotly mode bar visibility
    showPlotlyModeBar: false,  // Show/hide Plotly mode bar for all plots
    // Plot configuration (ranges, colorscales, etc.)
    plotConfigs: {},  // { plotId: { xRange: 'auto'|[min,max], yRange: 'auto'|[min,max], zRange: 'auto'|[min,max], colorscale: 'Viridis' } }
    // Detect Colors result cache
    lastDetectResult: null,  // Last result from /api/materials/detect
    // Phase D.4: Detect Colors per-chip library / Coil assignments.
    // detectAssign[hex] = { kind: 'none'|'Coil'|<preset name>,
    //                       coilGroup: 'A'..'Z', coilSign: '+'|'-' }
    detectAssign: {},
    // Phase D.4: active library used by the Detect Colors modal.
    // Falls back to AppState.selectedLibrary on every open. The header
    // dropdown overrides it for the duration of the modal.
    detectLibraryName: null,
    detectLibraryPresets: {},    // { presetName: { mu_r, jz, ... }, ... }
    detectLibraryMaterials: {},  // { matName: { rgb, mu_r, jz, ... }, ... }
    detectLibraryRaw: '',        // raw library YAML text (for verbatim splicing)
    // Material Library
    selectedLibrary: null,       // Active library filename (null = none)
    libraryAceEditor: null,      // Ace Editor instance inside Library modal
    currentLibraryFile: null,    // Currently selected filename in Library modal
    currentBHMaterial: null,     // Last rendered BH material {name, props} for axis toggle
    userFiles: [],               // Unified File Manager listing
    userFileSelection: new Set() // category + filename keys selected for bulk actions
};

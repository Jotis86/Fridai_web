/// <reference lib="webworker" />
// Runs Python (Pyodide) off the main thread so the UI never freezes while training.
import * as Comlink from 'comlink'
import type { PyodideInterface } from 'pyodide'

export const PYODIDE_VERSION = '314.0.8'
// Pure-Python wheel from PyPI, installed with micropip (not bundled with Pyodide).
const IMBALANCED_LEARN = 'imbalanced-learn==0.14.2'
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`
const PY_ROOT = '/home/pyodide'

// The fridai package is bundled as plain text and written into Pyodide's virtual filesystem.
const sources = import.meta.glob('../../python/fridai/*.py', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>

type PyFn = (...args: unknown[]) => string
interface Session {
  capabilities: PyFn
  target_info: PyFn
  quality_check: PyFn
  explore_column: PyFn
  correlations: PyFn
  scatter: PyFn
  outliers_overview: PyFn
  load_csv: PyFn
  load_sample: PyFn
  train: PyFn
  predict: PyFn
  what_if: PyFn
  export_notebook: PyFn
  leaderboard_estimate: PyFn
  leaderboard_start: PyFn
  leaderboard_step: PyFn
  leaderboard_result: PyFn
}

let session: Session | null = null
let booting: Promise<void> | null = null

async function boot(onProgress: (message: string) => void): Promise<void> {
  onProgress('Downloading the Python runtime')
  const { loadPyodide } = (await import(/* @vite-ignore */ `${INDEX_URL}pyodide.mjs`)) as {
    loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInterface>
  }
  const py = await loadPyodide({ indexURL: INDEX_URL })

  onProgress('Loading pandas and scikit-learn')
  await py.loadPackage(['pandas', 'scikit-learn', 'micropip'])

  onProgress('Installing imbalanced-learn')
  try {
    await py.runPythonAsync(`import micropip\nawait micropip.install('${IMBALANCED_LEARN}')`)
  } catch (err) {
    // Optional: everything except SMOTE keeps working without it.
    console.warn('imbalanced-learn could not be installed; SMOTE will be unavailable.', err)
  }

  onProgress('Starting FridAI')
  py.FS.mkdirTree(`${PY_ROOT}/fridai`)
  for (const [path, source] of Object.entries(sources)) {
    py.FS.writeFile(`${PY_ROOT}/fridai/${path.split('/').pop()}`, source)
  }
  py.runPython(`import sys\nif '${PY_ROOT}' not in sys.path: sys.path.insert(0, '${PY_ROOT}')`)
  session = py.pyimport('fridai.session') as unknown as Session
}

function call(fn: keyof Session, ...args: unknown[]): string {
  if (!session) throw new Error('Python is still loading.')
  return session[fn](...args)
}

const api = {
  init(onProgress: (message: string) => void): Promise<void> {
    booting ??= boot(onProgress).catch((err) => {
      booting = null
      throw err
    })
    return booting
  },
  capabilities: () => call('capabilities'),
  targetInfo: (target: string, problemType: string) => call('target_info', target, problemType),
  qualityCheck: (configJson: string) => call('quality_check', configJson),
  exploreColumn: (column: string) => call('explore_column', column),
  correlations: (method: string) => call('correlations', method),
  scatter: (x: string, y: string, color: string) => call('scatter', x, y, color),
  outliersOverview: () => call('outliers_overview'),
  loadCsv: (text: string, name: string) => call('load_csv', text, name),
  loadSample: (key: string) => call('load_sample', key),
  train: (configJson: string) => call('train', configJson),
  predict: (valuesJson: string) => call('predict', valuesJson),
  whatIf: (valuesJson: string, feature: string) => call('what_if', valuesJson, feature),
  exportNotebook: () => call('export_notebook'),
  leaderboardEstimate: (configJson: string) => call('leaderboard_estimate', configJson),
  leaderboardStart: (configJson: string) => call('leaderboard_start', configJson),
  leaderboardStep: (key: string) => call('leaderboard_step', key),
  leaderboardResult: () => call('leaderboard_result'),
}

export type WorkerApi = typeof api

Comlink.expose(api)

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'

async function waitForPython(page: Page) {
  await page.goto('/')
  await expect(page.getByText('Python ready')).toBeVisible()
}

test('classification: sample dataset → train → predict', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))

  await waitForPython(page)
  await page.getByRole('button', { name: /Customer churn/ }).click()

  await expect(page.getByRole('heading', { name: 'Customer churn (synthetic)' })).toBeVisible()
  await expect(page.getByText('Looks like an ID')).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/1-profile.png', fullPage: true })

  await page.getByRole('button', { name: /Continue to training/ }).click()
  await expect(page.getByRole('combobox')).toHaveValue('churn')
  await expect(page.getByRole('checkbox', { name: /customer_id/ })).not.toBeChecked()
  await page.screenshot({ path: 'test-results/screens/2-train.png', fullPage: true })

  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByText('Better than guessing')).toBeVisible()
  await expect(page.getByRole('img', { name: /Confusion matrix/ })).toBeVisible()

  await page.getByRole('button', { name: 'Predict', exact: true }).click()
  await expect(page.getByText('How sure it is')).toBeVisible()

  // What-if: sweeps the most important column for the case just predicted.
  await expect(page.getByRole('heading', { name: 'What if…?' })).toBeVisible()
  await expect(page.getByText(/for your case in “Try it”/)).toBeVisible()
  await expect(page.getByRole('img', { name: /How the prediction changes with/ })).toBeVisible()
  await expect(page.getByText(/The chance of “(Yes|No)”/)).toBeVisible()
  await page.getByLabel('Vary').selectOption('contract')
  await expect(page.getByRole('img', { name: 'How the prediction changes with contract' })).toBeVisible()
  await page.getByLabel('Vary').selectOption('tenure_months')
  await expect(page.getByRole('img', { name: 'How the prediction changes with tenure_months' })).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/3-results.png', fullPage: true })

  expect(errors).toEqual([])
})

test('regression: sample dataset → train → predict', async ({ page }) => {
  await waitForPython(page)
  await page.getByRole('button', { name: /Diabetes progression/ }).click()
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await expect(page.getByRole('radio', { name: 'Regression', exact: true })).toHaveAttribute('aria-checked', 'true')
  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByRole('img', { name: /actual versus predicted/ })).toBeVisible()
  await page.getByRole('button', { name: 'Predict', exact: true }).click()
  await expect(page.getByText('Prediction for progression')).toBeVisible()
  await expect(page.getByText(/the predicted progression goes from/)).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/4-regression.png', fullPage: true })
})

test('uploading a CSV and seeing a friendly error for a bad one', async ({ page }) => {
  await waitForPython(page)
  const rows = ['city;temp;rain', ...Array.from({ length: 30 }, (_, i) => `${['Madrid', 'Bilbao', 'Sevilla'][i % 3]};${10 + (i % 15)};${i % 3 === 1 ? 'yes' : 'no'}`)]
  await page.locator('input[type=file]').setInputFiles({ name: 'weather.csv', mimeType: 'text/csv', buffer: Buffer.from(rows.join('\n')) })
  await expect(page.getByRole('heading', { name: 'weather.csv' })).toBeVisible()
  await expect(page.getByText('Rows', { exact: true }).locator('..')).toContainText('30')

  await page.getByRole('button', { name: 'Load another' }).click()
  await page.locator('input[type=file]').setInputFiles({ name: 'tiny.csv', mimeType: 'text/csv', buffer: Buffer.from('a,b\n1,2\n') })
  await expect(page.getByRole('alert')).toContainText('at least 10 rows')
})

test('block 1: model choice, parameters, preprocessing, SMOTE and cross-validation', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await waitForPython(page)
  await page.getByRole('button', { name: /Customer churn/ }).click()
  await page.getByRole('button', { name: /Continue to training/ }).click()

  // Class balance is shown for classification targets.
  await expect(page.getByText('Class distribution')).toBeVisible()

  // Picking SVM switches scaling to its recommendation.
  await page.getByRole('radio', { name: /Support Vector Machine/ }).click()
  await expect(page.getByRole('radio', { name: 'Standard', exact: true })).toHaveAttribute('aria-checked', 'true')
  await page.getByText('Parameters').click()
  await page.getByRole('radio', { name: 'linear', exact: true }).click()
  await expect(page.getByText('Customised')).toBeVisible()

  await page.getByRole('radio', { name: 'Cap', exact: true }).click()
  const smote = page.getByRole('switch', { name: /SMOTE/ })
  await expect(smote).toBeEnabled()
  if ((await smote.getAttribute('aria-checked')) !== 'true') await smote.click()
  await page.getByRole('switch', { name: 'Cross-validation' }).click()
  await page.screenshot({ path: 'test-results/screens/5-train-options.png', fullPage: true })

  await page.getByRole('button', { name: 'Train model' }).click()
  const setup = page.getByLabel('Training setup')
  await expect(setup).toContainText('Support Vector Machine')
  await expect(setup).toContainText('Standard scaling')
  await expect(setup).toContainText('kernel=linear')
  await expect(setup).toContainText('SMOTE')
  await expect(setup).toContainText('5-fold CV')
  await expect(page.getByRole('heading', { name: 'Cross-validation' })).toBeVisible()
  await expect(page.getByRole('img', { name: /each cross-validation fold/ })).toBeVisible()
  await expect(page.getByText('Class balancing (SMOTE)')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Data preparation' })).toBeVisible()
  await expect(page.getByText(/outside .* – /).first()).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/6-results-options.png', fullPage: true })

  // Regression with another model and CV.
  await page.getByRole('button', { name: /Change setup/ }).click()
  await page.getByRole('combobox').selectOption('monthly_charges')
  await expect(page.getByRole('radio', { name: 'Regression', exact: true })).toHaveAttribute('aria-checked', 'true')
  await page.getByRole('radio', { name: /Gradient Boosting/ }).click()
  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByLabel('Training setup')).toContainText('Gradient Boosting')
  await expect(page.getByRole('img', { name: /R² for each cross-validation fold/ })).toBeVisible()
  expect(errors).toEqual([])
})

test('block 2: explore columns, correlations, relationships and outliers', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await waitForPython(page)
  await page.getByRole('button', { name: /Customer churn/ }).click()
  await page.getByRole('button', { name: 'Explore data' }).click()
  await expect(page.getByRole('heading', { name: 'Explore your data' })).toBeVisible()

  // Columns: numeric → histogram + box plot; categorical → bars.
  const list = page.getByRole('list', { name: 'Columns' })
  await list.getByRole('button', { name: /monthly_charges/ }).click()
  await expect(page.getByRole('img', { name: 'Histogram of monthly_charges' })).toBeVisible()
  await expect(page.getByRole('img', { name: 'Box plot of monthly_charges' })).toBeVisible()
  await expect(page.getByText(/The shape is/)).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/7-explore-numeric.png', fullPage: true })
  await list.getByRole('button', { name: /payment_method/ }).click()
  await expect(page.getByRole('img', { name: 'Bar chart of payment_method categories' })).toBeVisible()

  // Correlations → clicking a pair opens it in Relationships.
  await page.getByRole('radio', { name: 'Correlations' }).click()
  await expect(page.getByRole('img', { name: 'Correlation matrix heatmap' })).toBeVisible()
  await page.getByRole('radio', { name: 'Spearman' }).click()
  await expect(page.getByText(/Spearman also catches/)).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/8-explore-corr.png', fullPage: true })
  await page.getByRole('button', { name: /×/ }).first().click()
  await expect(page.getByRole('img', { name: /Scatter plot of/ })).toBeVisible()
  await expect(page.getByText(/Correlation r =/)).toBeVisible()

  // Relationships: colour by a category.
  await page.getByLabel('Colour by').selectOption('contract')
  await expect(page.getByRole('img', { name: /Scatter plot of/ })).toBeVisible()
  await page.screenshot({ path: 'test-results/screens/9-explore-scatter.png', fullPage: true })

  // Outliers overview.
  await page.getByRole('radio', { name: 'Outliers' }).click()
  await expect(page.getByRole('heading', { name: 'Outliers per column' })).toBeVisible()
  await expect(page.getByRole('img', { name: 'Share of outliers per numeric column' })).toBeVisible()

  await page.getByRole('button', { name: /Continue to training/ }).click()
  await expect(page.getByRole('heading', { name: 'Set up your model' })).toBeVisible()
  expect(errors).toEqual([])
})

test('leaderboard: compare, sort and train the suggested model', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await waitForPython(page)
  await page.getByRole('button', { name: /Customer churn/ }).click()
  await page.getByRole('button', { name: /Continue to training/ }).click()
  const compare = page.getByRole('button', { name: 'Compare all models' })
  await expect(page.getByLabel('Estimated time')).toContainText(/Estimated time: \d+ s to \d+ s/)
  await expect(page.getByText('No problems detected.')).toBeVisible()
  const table = page.getByRole('table', { name: 'Model comparison' })

  await compare.click()
  await expect(table).toBeVisible()
  await expect(table.getByRole('button', { name: /^Train (?!time)/ })).toHaveCount(4)
  await expect(table.getByRole('row', { name: /Support Vector Machine/ })).toContainText('Standard')
  await expect(table.getByRole('row', { name: /Random Forest/ })).toContainText('None')
  await expect(table.getByRole('row', { name: /Baseline/ })).toContainText('most frequent class')
  await expect(page.getByText('Technical tie')).toBeVisible()
  // The whole table, including the train buttons, fits without scrolling on a desktop.
  expect(await table.evaluate((t) => t.parentElement!.scrollWidth - t.parentElement!.clientWidth)).toBe(0)
  await page.screenshot({ path: 'test-results/screens/10-leaderboard.png', fullPage: true })

  await table.getByRole('button', { name: 'Train time' }).click()
  await expect(table.getByRole('columnheader', { name: 'Train time' })).toHaveAttribute('aria-sort', 'ascending')
  await expect(table.getByRole('row').nth(1)).toContainText('Logistic Regression')

  // The final model reproduces the cross-validation score of its row.
  const row = table.getByRole('row', { name: /Tie · suggested/ })
  await expect(row).toContainText('Logistic Regression')
  const cvScore = (await row.getByRole('cell').first().innerText()).split(' ')[0]
  await row.getByRole('button', { name: 'Train Logistic Regression' }).click()
  await expect(page.getByLabel('Training setup')).toContainText('Logistic Regression')
  await expect(page.getByLabel('Training setup')).toContainText('5-fold CV')
  await expect(page.getByText(cvScore).first()).toBeVisible()
  await expect(page.getByRole('status')).toContainText('Cross-validation was set to 5 folds')

  // Changing the setup makes the comparison stale, so it disappears.
  await page.getByRole('button', { name: /Change setup/ }).click()
  await expect(table).toBeVisible()
  await page.getByRole('radio', { name: 'Cap', exact: true }).click()
  await expect(table).toHaveCount(0)
  expect(errors).toEqual([])
})

test('leaderboard: cancel while a model is training', async ({ page }) => {
  await waitForPython(page)
  // Big enough for Random Forest to run for seconds, so the cancelling state can be observed.
  const rows = Array.from({ length: 4000 }, (_, i) => [i * 37, i * 53, i * 71, i * 97, i * 113].map((v) => v % 1009))
  const csv = ['a,b,c,d,y', ...rows.map((r) => r.join(','))].join('\n')
  await page.locator('input[type=file]').setInputFiles({ name: 'big.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  const train = page.getByRole('button', { name: 'Train model' })
  await page.getByRole('button', { name: 'Compare all models' }).click()
  await expect(page.getByRole('progressbar', { name: 'Comparison progress' })).toBeVisible()
  await expect(page.getByRole('status')).toContainText('Training Random Forest')
  await expect(train).toBeDisabled()

  // It says so, keeps training blocked until the current model ends, and leaves no table.
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.getByRole('status')).toContainText('Cancelling, finishing the current model')
  await expect(page.getByText('You can train once the current model finishes')).toBeVisible()
  await expect(train).toBeDisabled()
  await expect(page.getByRole('progressbar')).toHaveCount(0)
  await expect(train).toBeEnabled()
  await expect(page.getByRole('table', { name: 'Model comparison' })).toHaveCount(0)
})

test('leaderboard: SVM is skipped on big datasets', async ({ page }) => {
  await waitForPython(page)
  const rows = ['kind,a,b,y', ...Array.from({ length: 6500 }, (_, i) => `${i % 3 ? 'x' : 'z'},${(i * 37) % 101},${(i * 53) % 97},${((i * 37) % 101) + (i % 7)}`)]
  await page.locator('input[type=file]').setInputFiles({ name: 'big.csv', mimeType: 'text/csv', buffer: Buffer.from(rows.join('\n')) })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('button', { name: 'Compare all models' }).click()
  await expect(page.getByRole('row', { name: /Support Vector Regression/ })).toContainText('more than 5,000 training rows')
  await expect(page.getByRole('button', { name: 'Train Linear Regression' })).toBeVisible()

  // Picking SVM by hand warns about the time; SMOTE is only mentioned for classification.
  await page.getByRole('radio', { name: /Support Vector Regression/ }).click()
  await expect(page.getByText(/may take a while in the browser/)).not.toContainText('SMOTE')
  await page.getByRole('combobox').selectOption('kind')
  await page.getByRole('radio', { name: /Support Vector Machine/ }).click()
  await expect(page.getByText(/may take a while in the browser/)).toContainText('SMOTE creates extra rows, which adds more time')

  // A small file can go over the limit once SMOTE has balanced its classes.
  await page.getByRole('button', { name: /Back to data/ }).click()
  await page.getByRole('button', { name: 'Load another' }).click()
  const few = ['a,b,y', ...Array.from({ length: 2400 }, (_, i) => `${(i * 37) % 101},${(i * 53) % 97},${i % 12 ? 'common' : 'rare'}`)]
  await page.locator('input[type=file]').setInputFiles({ name: 'few.csv', mimeType: 'text/csv', buffer: Buffer.from(few.join('\n')) })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('radio', { name: /Support Vector Machine/ }).click()
  await expect(page.getByText(/3,520 training rows, counting the ones SMOTE adds, may take a while/)).toBeVisible()
  await page.getByRole('switch', { name: /SMOTE/ }).click()
  await expect(page.getByText(/may take a while in the browser/)).toHaveCount(0)
})

test('leaderboard: regression with a winner, a tie and negative R²', async ({ page }) => {
  await waitForPython(page)
  const table = page.getByRole('table', { name: 'Model comparison' })
  const compare = async () => {
    await page.getByRole('button', { name: /Continue to training/ }).click()
    await page.getByRole('button', { name: 'Compare all models' }).click()
    await expect(table).toBeVisible()
  }
  let seed = 1
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const upload = async (name: string, target: (a: number, noise: number) => number) => {
    seed = 1
    const rows = Array.from({ length: 300 }, () => {
      const [a, b, noise] = [random(), random(), random()]
      return [a, b, target(a, noise)].join(',')
    })
    await page.getByRole('button', { name: /Back to data/ }).click()
    await page.getByRole('button', { name: 'Load another' }).click()
    await page.locator('input[type=file]').setInputFiles({ name, mimeType: 'text/csv', buffer: Buffer.from(['a,b,y', ...rows].join('\n')) })
  }

  await page.getByRole('button', { name: /Diabetes progression/ }).click()
  await compare()
  await expect(table.getByRole('button', { name: /^Train (?!time)/ })).toHaveCount(4)
  await expect(page.getByText('✓ Clear winner')).toBeVisible()
  await expect(table.getByRole('row', { name: /Linear Regression/ })).toContainText('Best')
  await expect(table.getByRole('row', { name: /Baseline/ })).toContainText('Always the average')
  // The average scores an R² just below zero on rows it hasn't seen.
  await expect(table.getByRole('row', { name: /Baseline/ }).getByRole('cell').first()).toHaveText(/^-0\.\d+ ±/)
  // Lower MAE is better, so its first click sorts ascending.
  await table.getByRole('button', { name: 'CV MAE' }).click()
  await expect(table.getByRole('columnheader', { name: 'CV MAE' })).toHaveAttribute('aria-sort', 'ascending')
  await expect(table.getByRole('row').nth(1)).toContainText('Linear Regression')
  await page.screenshot({ path: 'test-results/screens/11-leaderboard-regression.png', fullPage: true })

  await upload('tie.csv', (a, noise) => a + (a > 0.5 ? 0.5 : 0) + noise - 0.5)
  await compare()
  await expect(page.getByText('Technical tie')).toBeVisible()
  await expect(table.getByRole('row', { name: /Tie · suggested/ })).toContainText('Linear Regression')

  await upload('noise.csv', (_, noise) => noise)
  await compare()
  await expect(page.getByText('! No clear signal')).toBeVisible()
  await expect(table.getByRole('row', { name: /Random Forest/ }).getByRole('cell').first()).toHaveText(/^-0\.\d+ ±/)
  await expect(table.getByText('Best', { exact: true })).toHaveCount(0)
})

test('quality warnings before and after training', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await waitForPython(page)
  let seed = 1
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const rows = Array.from({ length: 600 }, (_, i) => {
    const [a, b] = [random(), random()]
    const sold = a + random() > 1
    return [`u${i}`, a, b, sold ? 1 : 0, i % 12 ? 'common' : 'rare', sold ? 'yes' : 'no'].join(',')
  })
  const csv = ['user_id,a,b,refund,segment,sold', ...rows].join('\n')
  await page.locator('input[type=file]').setInputFiles({ name: 'sales.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) })
  await page.getByRole('button', { name: /Continue to training/ }).click()

  const before = page.getByRole('list', { name: 'Before you train' })
  await expect(before.getByRole('listitem')).toHaveCount(1)
  await expect(before).toContainText('“refund” predicts “sold” almost perfectly')
  await page.getByRole('checkbox', { name: /user_id/ }).click()
  await expect(before).toContainText('“user_id” looks like an ID')
  await page.screenshot({ path: 'test-results/screens/12-warnings-before.png', fullPage: true })
  await page.getByRole('checkbox', { name: /user_id/ }).click()
  await expect(before.getByRole('listitem')).toHaveCount(1)

  // Ignoring the leak: the results point at it again.
  await page.getByRole('button', { name: 'Train model' }).click()
  const after = page.getByRole('list', { name: 'Before you trust it' })
  await expect(after).toContainText('relies almost only on “refund”')
  await page.screenshot({ path: 'test-results/screens/13-warnings-after.png', fullPage: true })

  // Fixing it clears both lists.
  await page.getByRole('button', { name: /Change setup/ }).click()
  await page.getByRole('checkbox', { name: /refund/ }).click()
  await expect(before).toHaveCount(0)
  await expect(page.getByText('No problems detected.')).toBeVisible()
  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByText('✓ Better than guessing')).toBeVisible()
  await expect(after).toHaveCount(0)

  // Imbalanced target: quiet with SMOTE on (the default there), warns when it is off.
  await page.getByRole('button', { name: /Change setup/ }).click()
  await page.getByRole('combobox').selectOption('segment')
  const smote = page.getByRole('switch', { name: /SMOTE/ })
  await expect(smote).toHaveAttribute('aria-checked', 'true')
  await smote.click()
  await expect(before).toContainText('Don\'t trust accuracy here')
  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByText('! No better than guessing')).toBeVisible()
  await expect(page.getByText('! Important')).toHaveCount(0) // the headline is enough with a rare class
  expect(errors).toEqual([])
})

test('honest wording with small data', async ({ page }) => {
  await waitForPython(page)
  let seed = 1
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const upload = async (name: string, n: number) => {
    const rows = Array.from({ length: n }, () => {
      const [x, z] = [random(), random()]
      return [x, z, x > 0.8 && random() < 0.35 ? 'rare' : 'common'].join(',')
    })
    await page.locator('input[type=file]').setInputFiles({ name, mimeType: 'text/csv', buffer: Buffer.from(['x,z,y', ...rows].join('\n')) })
    await page.getByRole('button', { name: /Continue to training/ }).click()
  }

  // Too few rows: says that leakage wasn't checked and that the scores are unreliable.
  await upload('small.csv', 40)
  await page.getByRole('combobox').selectOption('z')
  const before = page.getByRole('list', { name: 'Before you train' })
  await expect(before).toContainText('it needs at least 50 rows and there are 40')
  await expect(before).toContainText('The test set will have only 8 rows')
  await expect(page.getByText('No problems detected.')).toHaveCount(0)
  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByRole('list', { name: 'Before you trust it' })).toContainText('has only 8 rows, so its scores are unreliable')
})

test('export notebook: example data included, own data only referenced', async ({ page }) => {
  await waitForPython(page)
  const exportNotebook = async () => {
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Export notebook' }).click()])
    const path = `test-results/notebooks/${download.suggestedFilename()}`
    await download.saveAs(path)
    const notebook = JSON.parse(readFileSync(path, 'utf8')) as { nbformat: number; cells: { cell_type: string; source: string[] }[] }
    const code = notebook.cells.filter((c) => c.cell_type === 'code').map((c) => c.source.join('')).join('\n')
    return { name: download.suggestedFilename(), notebook, code }
  }

  await page.getByRole('button', { name: /Diabetes progression/ }).click()
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('switch', { name: 'Cross-validation' }).click()
  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByRole('list', { name: 'Before you trust it' }).getByRole('listitem')).toHaveText(/^Good to know.*normal in an example/)
  await expect(page.getByText('The notebook includes this example dataset.')).toBeVisible()
  const sample = await exportNotebook()
  expect(sample.name).toBe('diabetes-progression-random-forest.ipynb')
  expect(sample.notebook.nbformat).toBe(4)
  expect(sample.notebook.cells[0].source.join('')).toMatch(/'python': '3\.\d+\.\d+', 'pandas': '3[^']+', 'scikit-learn': '1[^']+', 'imbalanced-learn': '0[^']+'/)
  expect(sample.code).toContain('RandomForestRegressor(')
  expect(sample.code).toContain('KFold(n_splits=5')
  await expect(page.getByRole('status')).toContainText('It runs on its own')

  // A user's file with a 0/1 target: the notebook has its name, not its rows.
  await page.getByRole('button', { name: /Change setup/ }).click()
  await page.getByRole('button', { name: /Back to data/ }).click()
  await page.getByRole('button', { name: 'Load another' }).click()
  const rows = Array.from({ length: 300 }, (_, i) => `${(i * 37) % 101};secret-${i % 4};${(i * 37) % 101 > 80 ? 1 : 0}`)
  const buffer = Buffer.from(['amount;kind;paid', ...rows].join('\n'))
  mkdirSync('test-results/notebooks', { recursive: true })
  writeFileSync('test-results/notebooks/my sales.csv', buffer)
  await page.locator('input[type=file]').setInputFiles({ name: 'my sales.csv', mimeType: 'text/csv', buffer })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('radio', { name: /Logistic Regression/ }).click()
  await expect(page.getByRole('switch', { name: /SMOTE/ })).toHaveAttribute('aria-checked', 'true')
  await page.getByRole('button', { name: 'Train model' }).click()
  await expect(page.getByText('names of your file and its columns, but not its rows. Without a header row, the first row counts as the column names.')).toBeVisible()
  const own = await exportNotebook()
  expect(own.name).toBe('my-sales-logistic-regression.ipynb')
  expect(own.code).toContain("CSV_PATH = 'my sales.csv'")
  expect(own.code).toContain('SMOTE(')
  expect(JSON.stringify(own.notebook)).not.toContain('secret-')
  await expect(page.getByRole('status')).toContainText('Put “my sales.csv” in the same folder')
  await page.screenshot({ path: 'test-results/screens/14-export.png' })
})

test('leaderboard: train buttons are fully visible on narrow screens', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 })
  await page.goto('/')
  await page.getByRole('button', { name: /Diabetes progression/ }).click()
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('button', { name: 'Compare all models' }).click()
  const buttons = page.getByRole('table', { name: 'Model comparison' }).getByRole('button', { name: /^Train (?!time)/ })
  await expect(buttons).toHaveCount(4)

  for (const width of [320, 375, 640]) {
    await page.setViewportSize({ width, height: 800 })
    for (const button of await buttons.all()) {
      await button.scrollIntoViewIfNeeded()
      // Undo any sideways scroll: the button has to be visible without looking for it.
      const clipped = await button.evaluate((el) => {
        const scroller = el.closest('table')!.parentElement!
        scroller.scrollLeft = 0
        const [b, s] = [el.getBoundingClientRect(), scroller.getBoundingClientRect()]
        const y = b.top + b.height / 2
        const onTop = [b.left + 2, b.right - 2].every((x) => el.contains(document.elementFromPoint(x, y)))
        return { left: b.left < s.left, right: b.right > Math.min(s.right, window.innerWidth), covered: !onTop }
      })
      expect(clipped, `${width}px, ${await button.getAttribute('aria-label')}`).toEqual({ left: false, right: false, covered: false })
    }
    // The page itself doesn't scroll sideways either (at 320px the site header is 7px too wide).
    if (width >= 375) expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0)
  }
})

test('results: the advice agrees when the test score is well below cross-validation', async ({ page }) => {
  await waitForPython(page)
  const values =
    '85y 63y 51y 26n 30n 4n 7n 1n 17n 81y 64y 91y 50n 60y 97y 72y 63y 54y 55y 93y 27n 81y 67y 0y 39n 85y 55y 3n 76y 72n 84y 17n 8n 86y 2n 54y 8n 29n 48n 42n 40n 2n 0n 12n 0n 67y 52y 64y 25n 61y 76y 38n 46n 99y 80y 98y 37n 68y 95y 65y'
  const rows = values.split(' ').map((v) => `${v.slice(0, -1)},${v.endsWith('y') ? 'yes' : 'no'}`)
  await page.locator('input[type=file]').setInputFiles({ name: 'gap.csv', mimeType: 'text/csv', buffer: Buffer.from(['x,y', ...rows].join('\n')) })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('radio', { name: /Logistic Regression/ }).click()
  await page.getByRole('switch', { name: 'Cross-validation' }).click()
  await page.getByRole('button', { name: 'Train model' }).click()
  // 12 test rows: cross-validation is steadier, but the page doesn't also say to believe only the lower score.
  const notes = page.getByRole('list', { name: 'Before you trust it' })
  await expect(notes).toContainText('Cross-validation gives a steadier estimate')
  await expect(notes).toContainText('expect something between the two')
  await expect(page.getByText('The note at the top explains how to read the gap')).toBeVisible()
  await expect(page.getByText(/lower number|trust the average/)).toHaveCount(0)
})

/** 1,500 rows: `sold` is balanced and `refund` copies it; `segment` has about 8% of rare rows. */
function salesCsv() {
  let seed = 1
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const rows = Array.from({ length: 1500 }, () => {
    const [a, b] = [random(), random()]
    const sold = a + random() > 1
    return [a, b, sold ? 1 : 0, b > 0.7 && random() < 0.27 ? 'rare' : 'common', sold ? 'yes' : 'no'].join(',')
  })
  return { name: 'sales.csv', mimeType: 'text/csv', buffer: Buffer.from(['a,b,refund,segment,sold', ...rows].join('\n')) }
}

test('leaderboard: comparing right after changing the target uses the same SMOTE as training', async ({ page }) => {
  await waitForPython(page)
  await page.locator('input[type=file]').setInputFiles(salesCsv())
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await expect(page.getByRole('list', { name: 'Before you train' })).toBeVisible()
  // Both in the same tick, before Python can say that the new target is imbalanced.
  await page.evaluate(() => {
    const select = document.querySelector('select')!
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(select, 'segment')
    select.dispatchEvent(new Event('change', { bubbles: true }))
    const compare = [...document.querySelectorAll('button')].find((b) => b.textContent === 'Compare all models')!
    compare.click()
  })
  const row = page.getByRole('row', { name: /Logistic Regression/ })
  await expect(row).toBeVisible()
  await expect(page.getByRole('switch', { name: /SMOTE/ })).toHaveAttribute('aria-checked', 'true')
  const [, mean, std] = (await row.innerText()).match(/([\d.]+%) ± ([\d.]+%)/)!
  await page.getByRole('button', { name: 'Train Logistic Regression' }).click()
  const cv = page.getByText('F1 (macro)', { exact: true }).locator('..')
  await expect(cv).toContainText(mean)
  await expect(cv).toContainText(std)
})

test('quality checks never show the verdict of the previous setup', async ({ page }) => {
  await waitForPython(page)
  await page.locator('input[type=file]').setInputFiles(salesCsv())
  await page.getByRole('button', { name: /Continue to training/ }).click()
  const leak = page.getByText('“refund” predicts “sold” almost perfectly')
  await expect(leak).toBeVisible()
  await page.getByRole('checkbox', { name: /refund/ }).click()
  await expect(page.getByText('No problems detected.')).toBeVisible()
  await expect(page.getByLabel('Estimated time')).toBeVisible()

  // Select the leak again and read the page as soon as it has been redrawn.
  const text = await page.getByRole('checkbox', { name: /refund/ }).evaluate(async (el: HTMLElement) => {
    el.click()
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))
    return document.body.innerText
  })
  expect(text).not.toContain('No problems detected.')
  expect(text).toContain('Checking this setup…')
  expect(text).toContain('Estimating the time…')
  await expect(leak).toBeVisible()
  await expect(page.getByText('Checking this setup…')).toHaveCount(0)
})

test('results: a single test row shows no broken charts or scores', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await waitForPython(page)
  const rows = Array.from({ length: 10 }, (_, i) => `${(i * 7) % 10},${(i * 3) % 10},${((i * 7) % 10) * 2.5 + (i % 3)}`)
  await page.locator('input[type=file]').setInputFiles({ name: 'ten.csv', mimeType: 'text/csv', buffer: Buffer.from(['a,b,y', ...rows].join('\n')) })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('slider', { name: /test/i }).fill('10')
  await page.getByRole('button', { name: 'Train model' }).click()
  const card = page.getByText('What drives the predictions').locator('xpath=ancestor::*[contains(@class,"rounded")][1]')
  await expect(card).toBeVisible()
  await card.scrollIntoViewIfNeeded()
  // Hovering the chart draws its tooltip, which formats the scores.
  const box = (await card.boundingBox())!
  for (const y of [0.45, 0.6, 0.75, 0.9]) await page.mouse.move(box.x + box.width / 2, box.y + box.height * y, { steps: 4 })
  await page.screenshot({ path: 'test-results/screens/16-one-test-row.png', fullPage: true })
  expect(errors).toEqual([])
  await expect(card).toContainText("can't be measured with a single test row")
  await expect(page.getByText('Needs at least 2 test rows')).toBeVisible()
  await expect(page.getByText('only 1 row, so its scores')).toBeVisible()
})

test('results: a perfect model on a rare class is not called worse than guessing', async ({ page }) => {
  await waitForPython(page)
  const rows = Array.from({ length: 1000 }, (_, i) => {
    const fraud = i % 67 === 3 // 15 of 1,000
    return `${((i * 37) % 101) + (fraud ? 1000 : 0)},${(i * 53) % 97},${(i * 71) % 89},${fraud ? 'fraud' : 'ok'}`
  })
  await page.locator('input[type=file]').setInputFiles({ name: 'fraud.csv', mimeType: 'text/csv', buffer: Buffer.from(['a,b,c,kind', ...rows].join('\n')) })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('radio', { name: /Logistic Regression/ }).click()
  await page.getByRole('button', { name: 'Train model' }).click()
  const notes = page.getByRole('list', { name: 'Before you trust it' })
  await expect(notes).toContainText('The model is almost perfect')
  await expect(page.getByText(/no better than always|less often than always/)).toHaveCount(0)
  await expect(page.getByText('! Important')).toHaveCount(1) // only the one about the column
})

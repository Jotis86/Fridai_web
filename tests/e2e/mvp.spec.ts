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

test('leaderboard: compare, cancel, sort and train the suggested model', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await waitForPython(page)
  await page.getByRole('button', { name: /Customer churn/ }).click()
  await page.getByRole('button', { name: /Continue to training/ }).click()
  const compare = page.getByRole('button', { name: 'Compare all models' })
  const table = page.getByRole('table', { name: 'Model comparison' })

  // Cancelling frees the UI at once and leaves no table behind.
  await compare.click()
  await expect(page.getByRole('progressbar', { name: 'Comparison progress' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Train model' })).toBeDisabled()
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.getByRole('progressbar')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Train model' })).toBeEnabled()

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

  // Changing the setup makes the comparison stale, so it disappears.
  await page.getByRole('button', { name: /Change setup/ }).click()
  await expect(table).toBeVisible()
  await page.getByRole('radio', { name: 'Cap', exact: true }).click()
  await expect(table).toHaveCount(0)
  expect(errors).toEqual([])
})

test('leaderboard: SVM is skipped on big datasets', async ({ page }) => {
  await waitForPython(page)
  const rows = ['a,b,y', ...Array.from({ length: 4000 }, (_, i) => `${(i * 37) % 101},${(i * 53) % 97},${((i * 37) % 101) + (i % 7)}`)]
  await page.locator('input[type=file]').setInputFiles({ name: 'big.csv', mimeType: 'text/csv', buffer: Buffer.from(rows.join('\n')) })
  await page.getByRole('button', { name: /Continue to training/ }).click()
  await page.getByRole('button', { name: 'Compare all models' }).click()
  await expect(page.getByRole('row', { name: /Support Vector Regression/ })).toContainText('more than 3,000 training rows')
  await expect(page.getByRole('button', { name: 'Train Linear Regression' })).toBeVisible()
})

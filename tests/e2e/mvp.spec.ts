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

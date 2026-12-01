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
  await expect(page.getByRole('radio', { name: 'Regression' })).toHaveAttribute('aria-checked', 'true')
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

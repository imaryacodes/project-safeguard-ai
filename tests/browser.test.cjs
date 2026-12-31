const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {createServer} = require('node:net');
const fs = require('node:fs');
const path = require('node:path');
const {after, afterEach, before, beforeEach, test} = require('node:test');
const {chromium} = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const PYTHON = process.env.SAFEGUARD_PYTHON || 'python';
const SCREENSHOT_DIR = path.join(ROOT, 'artifacts', 'phase9-browser');
let serverProcess;
let browser;
let baseUrl;
let serverOutput = '';

async function freePort() {
  const probe = createServer();
  await new Promise((resolve, reject) => {
    probe.once('error', reject);
    probe.listen(0, '127.0.0.1', resolve);
  });
  const port = probe.address().port;
  await new Promise((resolve, reject) => probe.close(error => error ? reject(error) : resolve()));
  return port;
}

async function waitForBackend() {
  const deadline = Date.now() + 30000;
  while (Date.now() < deadline) {
    if (serverProcess.exitCode !== null) {
      throw new Error(`Flask test server exited early.\n${serverOutput}`);
    }
    try {
      const response = await fetch(`${baseUrl}/health`, {signal: AbortSignal.timeout(1000)});
      if (response.ok) return;
    } catch (_) {
      await new Promise(resolve => setTimeout(resolve, 100));
    }
  }
  throw new Error(`Flask test server did not become ready.\n${serverOutput}`);
}

async function login(page, username = 'BrowserTest') {
  await page.locator('#usernameInput').fill(username);
  await page.locator('#passwordInput').fill('demo-only');
  await page.getByRole('button', {name: 'Enter Demo Workspace'}).click();
  await page.locator('#mainPage').waitFor({state: 'visible'});
}

async function classify(page, text) {
  await page.locator('#emailInput').fill(text);
  await page.locator('#classifyBtn').click();
}

before(async () => {
  const port = await freePort();
  baseUrl = `http://127.0.0.1:${port}`;
  const serverCode = [
    'import os',
    'from app import app',
    'app.run(host="127.0.0.1", port=int(os.environ["SAFEGUARD_TEST_PORT"]),',
    '        debug=False, threaded=True, use_reloader=False)',
  ].join('\n');
  serverProcess = spawn(PYTHON, ['-c', serverCode], {
    cwd: ROOT,
    env: {...process.env, SAFEGUARD_TEST_PORT: String(port), AUTO_OPEN_BROWSER: '0'},
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  serverProcess.stdout.on('data', chunk => { serverOutput += chunk.toString(); });
  serverProcess.stderr.on('data', chunk => { serverOutput += chunk.toString(); });
  await waitForBackend();

  // Use Playwright's Chrome channel so no unpinned browser download is needed.
  browser = await chromium.launch({channel: 'chrome', headless: true});
  fs.mkdirSync(SCREENSHOT_DIR, {recursive: true});
  console.log(`Browser test host: Chrome ${browser.version()}`);
});

after(async () => {
  if (browser) await browser.close();
  if (serverProcess && serverProcess.exitCode === null) {
    serverProcess.kill();
  }
});

beforeEach(async context => {
  context.browserContext = await browser.newContext({viewport: {width: 1365, height: 900}});
  context.page = await context.browserContext.newPage();
  context.pageErrors = [];
  context.page.on('pageerror', error => context.pageErrors.push(error.message));
  await context.page.goto(baseUrl, {waitUntil: 'domcontentloaded'});
});

afterEach(async context => {
  if (context.browserContext) await context.browserContext.close();
});

test('renders the initial page and backend status', async context => {
  const {page} = context;
  assert.equal(await page.title(), 'SafeGuard AI — SMS Spam Classifier');
  await page.getByText('SMS Spam Classification Demo').waitFor({state: 'visible'});
  await page.locator('#backendStatusText').waitFor({state: 'visible'});
  await page.waitForFunction(() => /API ONLINE/.test(document.querySelector('#backendStatusText').textContent));
  assert.equal(await page.locator('#mainPage').isVisible(), false);
});

test('classifies ham and spam and persists a history entry', async context => {
  const {page} = context;
  await login(page, 'ValidFlows');
  await classify(page, 'Hi, are we still meeting tomorrow at 3pm to review the report?');
  await page.getByText('LIKELY HAM', {exact: true}).waitFor({state: 'visible'});
  await classify(page, 'CONGRATULATIONS! You have won a FREE prize! Call now to claim!');
  await page.getByText('LIKELY SPAM', {exact: true}).waitFor({state: 'visible'});
  const history = await page.evaluate(key => JSON.parse(localStorage.getItem(key)), 'safeguard_history_ValidFlows');
  assert.equal(history.scanHistory.length, 2);
  assert.deepEqual(context.pageErrors, []);
});

test('rejects empty and oversized input before sending a request', async context => {
  const {page} = context;
  await login(page, 'InputBounds');
  let requests = 0;
  page.on('request', request => { if (request.url().endsWith('/predict')) requests += 1; });
  await page.locator('#classifyBtn').click();
  assert.match(await page.locator('#errorBox').innerText(), /enter some message text/i);
  await page.locator('#emailInput').fill('   \t ');
  await page.locator('#classifyBtn').click();
  assert.match(await page.locator('#errorBox').innerText(), /enter some message text/i);
  await page.locator('#emailInput').evaluate(element => { element.value = 'x'.repeat(10001); });
  await page.locator('#classifyBtn').click();
  assert.match(await page.locator('#errorBox').innerText(), /exceeds maximum length of 10000/i);
  assert.equal(requests, 0);
});

test('shows a network error when the API is unavailable', async context => {
  const {page} = context;
  await login(page, 'NetworkFailure');
  await page.route('**/predict', route => route.abort());
  await classify(page, 'A short message for a network failure test.');
  await page.locator('#errorBox').waitFor({state: 'visible'});
  assert.match(await page.locator('#errorBox').innerText(), /could not connect/i);
});

test('shows timeout feedback after the request abort timer fires', async context => {
  const {page} = context;
  await page.addInitScript(() => {
    const realSetTimeout = window.setTimeout.bind(window);
    window.setTimeout = (callback, delay, ...args) =>
      realSetTimeout(callback, delay === 15000 ? 40 : delay, ...args);
  });
  await page.reload();
  await login(page, 'TimeoutFlow');
  await page.route('**/predict', async route => {
    await new Promise(resolve => setTimeout(resolve, 1000));
    try {
      await route.fulfill({status: 200, contentType: 'application/json', body: '{"label":"ham"}'});
    } catch (_) {
      // The page's abort controller has already ended this request.
    }
  });
  await classify(page, 'A request that will exceed the frontend timeout.');
  await page.locator('#errorBox').waitFor({state: 'visible', timeout: 3000});
  assert.match(await page.locator('#errorBox').innerText(), /request timed out/i);
});

test('handles HTTP 429 and displays Retry-After', async context => {
  const {page} = context;
  await login(page, 'RateLimitFlow');
  await page.route('**/predict', route => route.fulfill({
    status: 429,
    headers: {'Retry-After': '60'},
    contentType: 'application/json',
    body: JSON.stringify({error: 'Rate limit exceeded.', retry_after_seconds: 60}),
  }));
  await classify(page, 'A request that is rate limited.');
  await page.locator('#errorBox').waitFor({state: 'visible'});
  assert.match(await page.locator('#errorBox').innerText(), /wait 60 seconds/i);
});

test('handles malformed JSON and an unexpected success payload', async context => {
  const {page} = context;
  await login(page, 'MalformedResponses');
  await page.route('**/predict', route => route.fulfill({
    status: 200,
    contentType: 'application/json',
    body: '{malformed',
  }));
  await classify(page, 'A message with a malformed API response.');
  await page.locator('#errorBox').waitFor({state: 'visible'});
  assert.match(await page.locator('#errorBox').innerText(), /invalid JSON response/i);

  await page.unroute('**/predict');
  await page.route('**/predict', route => route.fulfill({
    status: 200,
    contentType: 'application/json',
    body: JSON.stringify({note: 'missing label'}),
  }));
  await classify(page, 'A message with an unexpected API response shape.');
  await page.locator('#errorBox').waitFor({state: 'visible'});
  assert.match(await page.locator('#errorBox').innerText(), /unexpected prediction payload/i);
});

test('does not create a duplicate request while one is pending', async context => {
  const {page} = context;
  await login(page, 'DuplicateGuard');
  let calls = 0;
  await page.route('**/predict', async route => {
    calls += 1;
    await new Promise(resolve => setTimeout(resolve, 250));
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({label: 'ham', confidence: 94, ham_prob: 94, spam_prob: 6, note: 'Test response.'}),
    });
  });
  await page.locator('#emailInput').fill('Repeated submission test message.');
  await page.locator('#classifyBtn').click();
  await page.evaluate(() => classify());
  await page.locator('#resultBox').waitFor({state: 'visible'});
  assert.equal(calls, 1);
});

test('clears the visible result and clears scan history', async context => {
  const {page} = context;
  await login(page, 'ClearHistory');
  await classify(page, 'Hello, could you send the meeting agenda today?');
  await page.locator('#resultBox').waitFor({state: 'visible'});
  await page.getByRole('button', {name: 'Prize Winner'}).click();
  assert.equal(await page.locator('#resultBox').isVisible(), false);

  await classify(page, 'Hello, could you send the meeting agenda today?');
  await page.locator('#resultBox').waitFor({state: 'visible'});
  await page.getByRole('button', {name: 'Dashboard'}).click();
  const clear = page.locator('#clearHistoryBtn');
  await clear.click();
  assert.match(await clear.innerText(), /confirm clear/i);
  await clear.click();
  await page.waitForFunction(() => document.querySelector('#d-total').textContent === '0');
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('safeguard_history_ClearHistory')));
  assert.equal(saved.scanHistory.length, 0);
});

test('handles unavailable and corrupted localStorage without overwriting data', async context => {
  const {page} = context;
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      configurable: true,
      get() { throw new DOMException('blocked for test', 'SecurityError'); },
    });
  });
  await page.reload();
  await login(page, 'StorageUnavailable');
  assert.match(await page.locator('#storageWarn').innerText(), /localStorage is unavailable/i);

  await context.browserContext.close();
  context.browserContext = await browser.newContext({viewport: {width: 1365, height: 900}});
  context.page = await context.browserContext.newPage();
  await context.page.addInitScript(() => localStorage.setItem('safeguard_history_CorruptedStore', '{bad json'));
  await context.page.goto(baseUrl, {waitUntil: 'domcontentloaded'});
  await login(context.page, 'CorruptedStore');
  assert.match(await context.page.locator('#storageWarn').innerText(), /could not be parsed/i);
  await classify(context.page, 'A valid message after corrupted history was found.');
  await context.page.locator('#resultBox').waitFor({state: 'visible'});
  const stored = await context.page.evaluate(() => localStorage.getItem('safeguard_history_CorruptedStore'));
  assert.equal(stored, '{bad json');
});

test('renders XSS payloads as text, not executable markup', async context => {
  const {page} = context;
  await login(page, 'XssPayload');
  const payload = '<img src=x onerror="window.__safeGuardXss=1">';
  await classify(page, payload);
  await page.locator('#resultBox').waitFor({state: 'visible'});
  await page.getByRole('button', {name: 'Dashboard'}).click();
  await page.locator('#historyBody').waitFor({state: 'visible'});
  assert.equal(await page.locator('#historyBody img').count(), 0);
  assert.equal(await page.evaluate(() => window.__safeGuardXss), undefined);
  assert.match(await page.locator('#historyBody').innerText(), /<img src=x onerror=/i);

  await context.browserContext.close();
  context.browserContext = await browser.newContext({viewport: {width: 1365, height: 900}});
  context.page = await context.browserContext.newPage();
  await context.page.goto(baseUrl, {waitUntil: 'domcontentloaded'});
  await login(context.page, 'XssApiNote');
  const notePayload = '<svg onload="window.__safeGuardXss=2">';
  await context.page.route('**/predict', route => route.fulfill({
    status: 200,
    contentType: 'application/json',
    body: JSON.stringify({label: 'ham', note: notePayload}),
  }));
  await classify(context.page, 'A response note XSS rendering check.');
  await context.page.locator('#resultBox').waitFor({state: 'visible'});
  assert.equal(await context.page.locator('#resultNote svg').count(), 0);
  assert.equal(await context.page.evaluate(() => window.__safeGuardXss), undefined);
  assert.equal(await context.page.locator('#resultNote').innerText(), notePayload);
});

test('supports keyboard navigation with visible focus and captures responsive screenshots', async context => {
  const {page} = context;
  await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'usernameInput');
  await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'passwordInput');
  await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(() => document.activeElement.classList.contains('login-btn')), true);
  const outline = await page.evaluate(() => {
    const style = getComputedStyle(document.activeElement);
    return {style: style.outlineStyle, width: style.outlineWidth};
  });
  assert.equal(outline.style, 'solid');
  assert.ok(Number.parseFloat(outline.width) >= 2, `focus outline should be visible: ${outline.width}`);

  await login(page, 'ResponsiveScreenshots');
  const viewports = [
    ['desktop', 1365, 900],
    ['tablet', 768, 1024],
    ['mobile', 390, 844],
  ];
  for (const [name, width, height] of viewports) {
    await page.setViewportSize({width, height});
    await page.waitForTimeout(100);
    const dimensions = await page.evaluate(() => ({
      viewport: window.innerWidth,
      document: document.documentElement.scrollWidth,
      app: document.querySelector('#mainPage').getBoundingClientRect().width,
    }));
    assert.ok(dimensions.app <= width, `${name}: app width ${dimensions.app} exceeds ${width}`);
    assert.ok(dimensions.document <= width, `${name}: horizontal overflow ${dimensions.document} > ${width}`);
    await page.screenshot({path: path.join(SCREENSHOT_DIR, `${name}.png`), fullPage: true});
  }
});

// @ts-check
const { test, expect } = require('@playwright/test');

// The decider behind the console is stubbed in every test: `page.route` answers the health and
// the decision resource of the http BC, so the suite covers the console, not the decider.

const HEALTH = {
  status: 'ok',
  model: 'strands-decider-12B-gemma4-v2-2611',
  interface: 'strands-decider',
  backend: 'lightmetal',
  max_length: 8192,
};

const STATE = 'Help! My payouts have been failing for 3 days.';

// the question of the request the console opens with, and the questions of the Java example
const OPENING_NAMES = ['positive'];
const JAVA_NAMES = ['urgent', 'cause', 'severity'];

const EXAMPLE_BODY = '{"state":"Help! My payouts have been failing for 3 days.","questions":{'
  + '"urgent":{"type":"noul","instructions":"Does this convey urgency?"},'
  + '"team":{"type":"choice","instructions":"Which team should handle this?",'
  + '"criteria":{"billing":"payments, payouts","technical":"bugs, outages"}},'
  + '"anger":{"type":"score","instructions":"How frustrated is the writer?",'
  + '"criteria":["calm","frustrated","furious"]}}}';

// answers listed against the order of the questions, as a decider is free to do
const EXAMPLE_ANSWERS = {
  model: HEALTH.model,
  answers: {
    anger: {
      type: 'score', score: 1.19, legend: { 0: 'calm', 1: 'frustrated', 2: 'furious' },
      probabilities: { 0: 0.0016, 1: 0.8068, 2: 0.1916 }, confidence: 0.6036,
    },
    team: {
      type: 'choice', choice: 'billing',
      probabilities: { technical: 0.0367, billing: 0.9633 }, confidence: 0.9266,
    },
    urgent: { type: 'noul', noul: 0.9966 },
  },
  usage: { input_tokens: 238, output_tokens: 3 },
  latency_ms: 412.5,
};

const NOUL_ANSWER = {
  model: HEALTH.model,
  answers: { urgent: { type: 'noul', noul: 0.9966 } },
  usage: { input_tokens: 31, output_tokens: 1 },
  latency_ms: 80,
};

/** Opens the console and, unless the example is wanted, empties the request it opens with. */
const openConsole = async (page, { keepExample = false } = {}) => {
  await page.route('**/health', route => route.fulfill({ json: HEALTH }));
  await page.goto('/');
  await expect(page.getByText(HEALTH.model)).toBeVisible();
  if (keepExample) return;
  await page.getByLabel('State').fill('');
  for (const _ of OPENING_NAMES) {
    await page.getByRole('button', { name: 'Remove question 1', exact: true }).click();
  }
  await expect(question(page, 1)).toHaveCount(0);
};

/** Stubs the decision resource; returns the bodies of the requests it received. */
const stubDecision = async (page, { status = 200, json = NOUL_ANSWER } = {}) => {
  const bodies = [];
  await page.route('**/v1/systemone', async (route) => {
    bodies.push(route.request().postData());
    await route.fulfill({ status, json });
  });
  return bodies;
};

/** Stubs the decision resource so that it answers only after `release()`. */
const stubHeldDecision = async (page) => {
  let release;
  const held = new Promise((resolve) => { release = resolve; });
  await page.unroute('**/v1/systemone');
  await page.route('**/v1/systemone', async (route) => {
    await held;
    await route.fulfill({ json: NOUL_ANSWER });
  });
  return release;
};

const question = (page, position) =>
  page.getByRole('group', { name: `Question ${position}`, exact: true });

const addQuestion = async (page, position, { name = '', type = 'noul', instructions = '' } = {}) => {
  await page.getByRole('button', { name: 'Add question' }).click();
  const group = question(page, position);
  await group.getByLabel('Name', { exact: true }).fill(name);
  await group.getByLabel('Type').selectOption(type);
  await group.getByLabel('Instructions').fill(instructions);
  return group;
};

const addOption = async (group, position, label, description = '') => {
  await group.getByRole('button', { name: 'Add option' }).click();
  const option = group.getByRole('group', { name: `Option ${position}`, exact: true });
  await option.getByLabel('Label').fill(label);
  await option.getByLabel('Description').fill(description);
};

const addLevel = async (group, position, label) => {
  await group.getByRole('button', { name: 'Add level' }).click();
  await group.getByLabel(`Level ${position}`, { exact: true }).fill(label);
};

const fillExample = async (page) => {
  await page.getByLabel('State').fill(STATE);
  await addQuestion(page, 1, { name: 'urgent', instructions: 'Does this convey urgency?' });
  const team = await addQuestion(page, 2, { name: 'team', type: 'choice', instructions: 'Which team should handle this?' });
  await addOption(team, 1, 'billing', 'payments, payouts');
  await addOption(team, 2, 'technical', 'bugs, outages');
  const anger = await addQuestion(page, 3, { name: 'anger', type: 'score', instructions: 'How frustrated is the writer?' });
  await addLevel(anger, 1, 'calm');
  await addLevel(anger, 2, 'frustrated');
  await addLevel(anger, 3, 'furious');
};

const decide = page => page.getByRole('button', { name: 'Decide' }).click();

const decideExample = async (page) => {
  await openConsole(page);
  const bodies = await stubDecision(page, { json: EXAMPLE_ANSWERS });
  await fillExample(page);
  await decide(page);
  await expect(page.getByRole('region', { name: 'Answers', exact: true })).toBeVisible();
  return bodies;
};

const answer = (page, name) => page.getByRole('region', { name: `Answer ${name}`, exact: true });

/** The system clipboard is outside the console: it is replaced by a recorder. */
const stubClipboard = page => page.addInitScript(() => {
  const copied = [];
  Object.defineProperty(navigator, 'clipboard', {
    configurable: true,
    value: { writeText: async (text) => { copied.push(text); }, copied },
  });
});

const copiedTexts = page => page.evaluate(() => navigator.clipboard['copied']);

test.describe('R1: show the decider', () => {
  test('R1.1 — shows the name and the context window of the loaded decider', async ({ page }) => {
    await openConsole(page);
    await expect(page.getByText(HEALTH.model)).toBeVisible();
    await expect(page.getByText('8,192 tokens')).toBeVisible();
  });

  const silentDeciders = [
    { how: 'refuses the connection', respond: route => route.abort() },
    { how: 'answers with an error', respond: route => route.fulfill({ status: 503, body: 'unavailable' }) },
  ];
  for (const { how, respond } of silentDeciders) {
    test(`R1.2 — shows that the decider is unreachable when it ${how}`, async ({ page }) => {
      await page.route('**/health', respond);
      await page.goto('/');
      await expect(page.getByText('The decider is unreachable.')).toBeVisible();
    });
  }
});

test.describe('R2: edit a request', () => {
  test('R2.1 — opens with one sentence as the state and one noul question', async ({ page }) => {
    await openConsole(page, { keepExample: true });
    await expect(page.getByLabel('State')).toHaveValue('Java is a great programming language.');
    const group = question(page, 1);
    await expect(group.getByLabel('Name', { exact: true })).toHaveValue('positive');
    await expect(group.getByLabel('Type')).toHaveValue('noul');
    await expect(group.getByLabel('Instructions')).toHaveValue('Is this statement positive?');
    await expect(question(page, 2)).toHaveCount(0);
  });

  test.beforeEach(async ({ page }, testInfo) => {
    if (!testInfo.title.startsWith('R2.1 ')) await openConsole(page);
  });

  test('R2.2 — appends an empty noul question', async ({ page }) => {
    await addQuestion(page, 1, { name: 'first' });
    await page.getByRole('button', { name: 'Add question' }).click();
    await expect(question(page, 1).getByLabel('Name', { exact: true })).toHaveValue('first');
    const added = question(page, 2);
    await expect(added.getByLabel('Name', { exact: true })).toHaveValue('');
    await expect(added.getByLabel('Type')).toHaveValue('noul');
    await expect(added.getByLabel('Instructions')).toHaveValue('');
  });

  test('R2.3 — offers a name, a type, and instructions for every question', async ({ page }) => {
    await addQuestion(page, 1, { type: 'choice' });
    await addQuestion(page, 2, { type: 'score' });
    for (const position of [1, 2]) {
      await expect(question(page, position).getByLabel('Name', { exact: true })).toBeEditable();
      await expect(question(page, position).getByLabel('Type')).toBeEnabled();
      await expect(question(page, position).getByLabel('Instructions')).toBeEditable();
    }
  });

  test('R2.4 — offers the types noul, choice, and score', async ({ page }) => {
    const group = await addQuestion(page, 1);
    await expect(group.getByLabel('Type').getByRole('option')).toHaveText(['noul', 'choice', 'score']);
  });

  test('R2.5 — offers a description for true and for false on a noul question only', async ({ page }) => {
    const group = await addQuestion(page, 1);
    await expect(group.getByLabel('Description of true')).toBeEditable();
    await expect(group.getByLabel('Description of false')).toBeEditable();
    await group.getByLabel('Type').selectOption('choice');
    await expect(group.getByLabel('Description of true')).toHaveCount(0);
    await expect(group.getByLabel('Description of false')).toHaveCount(0);
  });

  test('R2.6 — adds and removes the options of a choice question', async ({ page }) => {
    const group = await addQuestion(page, 1, { type: 'choice' });
    await addOption(group, 1, 'billing', 'payments, payouts');
    await addOption(group, 2, 'technical', 'bugs, outages');
    await group.getByRole('button', { name: 'Remove option 1', exact: true }).click();
    const remaining = group.getByRole('group', { name: 'Option 1', exact: true });
    await expect(remaining.getByLabel('Label')).toHaveValue('technical');
    await expect(remaining.getByLabel('Description')).toHaveValue('bugs, outages');
    await expect(group.getByRole('group', { name: 'Option 2', exact: true })).toHaveCount(0);
  });

  test('R2.7 — adds and removes the levels of a score question, in the order entered', async ({ page }) => {
    const group = await addQuestion(page, 1, { type: 'score' });
    await addLevel(group, 1, 'calm');
    await addLevel(group, 2, 'frustrated');
    await addLevel(group, 3, 'furious');
    await group.getByRole('button', { name: 'Remove level 2', exact: true }).click();
    await expect(group.getByLabel('Level 1', { exact: true })).toHaveValue('calm');
    await expect(group.getByLabel('Level 2', { exact: true })).toHaveValue('furious');
    await expect(group.getByLabel('Level 3', { exact: true })).toHaveCount(0);
  });

  test('R2.8 — keeps the name and the instructions when the type changes', async ({ page }) => {
    const group = await addQuestion(page, 1, { name: 'anger', instructions: 'How frustrated is the writer?' });
    await group.getByLabel('Type').selectOption('score');
    await expect(group.getByLabel('Name', { exact: true })).toHaveValue('anger');
    await expect(group.getByLabel('Instructions')).toHaveValue('How frustrated is the writer?');
  });

  test('R2.9 — discards the fields of the previous type when the type changes', async ({ page }) => {
    const group = await addQuestion(page, 1);
    await group.getByLabel('Description of true').fill('it is urgent');
    await group.getByLabel('Type').selectOption('choice');
    await addOption(group, 1, 'billing');
    await group.getByLabel('Type').selectOption('score');
    await addLevel(group, 1, 'calm');
    await group.getByLabel('Type').selectOption('choice');
    await expect(group.getByRole('group', { name: 'Option 1', exact: true })).toHaveCount(0);
    await group.getByLabel('Type').selectOption('score');
    await expect(group.getByLabel('Level 1', { exact: true })).toHaveCount(0);
    await group.getByLabel('Type').selectOption('noul');
    await expect(group.getByLabel('Description of true')).toHaveValue('');
  });

  test('R2.10 — removes a question from the request', async ({ page }) => {
    await addQuestion(page, 1, { name: 'first' });
    await addQuestion(page, 2, { name: 'second' });
    await page.getByRole('button', { name: 'Remove question 1', exact: true }).click();
    await expect(question(page, 1).getByLabel('Name', { exact: true })).toHaveValue('second');
    await expect(question(page, 2)).toHaveCount(0);
  });
});

test.describe('R3: submit a request', () => {
  test('R3.1 — sends the state and every question with its type, in the order shown', async ({ page }) => {
    const bodies = await decideExample(page);
    expect(bodies).toEqual([EXAMPLE_BODY]);
  });

  test('R3.1 — keeps the order shown for names that look like numbers', async ({ page }) => {
    await openConsole(page);
    const bodies = await stubDecision(page);
    await addQuestion(page, 1, { name: '2' });
    await addQuestion(page, 2, { name: '1' });
    await decide(page);
    await expect.poll(() => bodies).toEqual([
      '{"state":"","questions":{"2":{"type":"noul","instructions":""},"1":{"type":"noul","instructions":""}}}',
    ]);
  });

  test('R3.2 — sends a request that breaks the rules of the decider', async ({ page }) => {
    await openConsole(page);
    const bodies = await stubDecision(page, { status: 422, json: { detail: 'state must not be empty' } });
    const lonely = await addQuestion(page, 1, { name: 'team', type: 'choice' });
    await addOption(lonely, 1, 'billing');
    await addQuestion(page, 2, { name: 'anger', type: 'score' });
    await decide(page);
    await expect.poll(() => bodies).toEqual([
      '{"state":"","questions":{"team":{"type":"choice","instructions":"","criteria":{"billing":""}},'
      + '"anger":{"type":"score","instructions":"","criteria":[]}}}',
    ]);
  });

  const nameProblems = [
    { req: 'R3.3', problem: 'a question without a name', names: ['urgent', ' '], message: 'Question 2 has no name.' },
    { req: 'R3.4', problem: 'a repeated name', names: ['urgent', 'team', 'urgent'], message: 'The name "urgent" is used by more than one question.' },
  ];
  for (const { req, problem, names, message } of nameProblems) {
    test(`${req} — does not send a request with ${problem}`, async ({ page }) => {
      await openConsole(page);
      const bodies = await stubDecision(page);
      for (const [index, name] of names.entries()) {
        await addQuestion(page, index + 1, { name });
      }
      await decide(page);
      await expect(page.getByRole('alert')).toHaveText(message);
      await expect(page.getByRole('button', { name: 'Decide' })).toBeEnabled();
      expect(bodies).toEqual([]);
    });
  }

  test('R3.5 — omits an empty description of true or false', async ({ page }) => {
    await openConsole(page);
    const bodies = await stubDecision(page);
    const group = await addQuestion(page, 1, { name: 'urgent' });
    await group.getByLabel('Description of false').fill('no deadline is named');
    await decide(page);
    await expect.poll(() => bodies).toEqual([
      '{"state":"","questions":{"urgent":{"type":"noul","instructions":"","criteria":{"false":"no deadline is named"}}}}',
    ]);
  });

  test('R3.6 — accepts no further submission while a request is in flight', async ({ page }) => {
    await openConsole(page);
    const release = await stubHeldDecision(page);
    await addQuestion(page, 1, { name: 'urgent' });
    await decide(page);
    await expect(page.getByRole('button', { name: 'Decide' })).toBeDisabled();
    release();
    await expect(page.getByRole('button', { name: 'Decide' })).toBeEnabled();
  });

  const previousOutcomes = [
    { outcome: 'answers', stub: {}, region: 'Answers' },
    { outcome: 'rejection', stub: { status: 422, json: { detail: 'state must not be empty' } }, region: 'Rejection' },
  ];
  for (const { outcome, stub, region } of previousOutcomes) {
    test(`R3.7 — removes the ${outcome} of the previous request`, async ({ page }) => {
      await openConsole(page);
      await stubDecision(page, stub);
      await addQuestion(page, 1, { name: 'urgent' });
      await decide(page);
      await expect(page.getByRole('region', { name: region, exact: true })).toBeVisible();
      const release = await stubHeldDecision(page);
      await decide(page);
      await expect(page.getByText('Waiting for the decider…')).toBeVisible();
      await expect(page.getByRole('region', { name: region, exact: true })).toHaveCount(0);
      release();
    });
  }

  test('R3.8 — shows one answer per question, in the order of the questions', async ({ page }) => {
    await decideExample(page);
    await expect(page.getByRole('heading', { level: 3 })).toHaveText(['urgent', 'team', 'anger']);
  });

  test('R3.9 — shows the probability of true of a noul answer', async ({ page }) => {
    await decideExample(page);
    await expect(answer(page, 'urgent').getByRole('meter', { name: 'true' })).toBeVisible();
    await expect(answer(page, 'urgent').getByRole('listitem')).toHaveText(/99\.66%/);
  });

  test('R3.10 — shows the chosen option, the confidence, and a bar per option', async ({ page }) => {
    await decideExample(page);
    const team = answer(page, 'team');
    await expect(team.getByRole('definition')).toHaveText(['billing', '92.66%']);
    await expect(team.getByRole('meter')).toHaveCount(2);
    await expect(team.getByRole('meter', { name: 'billing' })).toBeVisible();
    await expect(team.getByRole('meter', { name: 'technical' })).toBeVisible();
    await expect(team.getByRole('listitem')).toHaveText([/billing\s*96\.33%/, /technical\s*3\.67%/]);
  });

  test('R3.11 — shows the score, the confidence, and a bar per level', async ({ page }) => {
    await decideExample(page);
    const anger = answer(page, 'anger');
    await expect(anger.getByRole('definition')).toHaveText(['1.19', '60.36%']);
    await expect(anger.getByRole('meter')).toHaveCount(3);
    await expect(anger.getByRole('meter', { name: 'frustrated' })).toBeVisible();
    await expect(anger.getByRole('listitem')).toHaveText([/calm\s*0\.16%/, /frustrated\s*80\.68%/, /furious\s*19\.16%/]);
  });

  test('R3.12 — shows the input tokens and the latency that the decider reports', async ({ page }) => {
    await decideExample(page);
    await expect(page.getByText('238 input tokens, 412.5 ms')).toBeVisible();
  });

  test('R3.13 — shows the text of a rejection unchanged', async ({ page }) => {
    const detail = "question 'team': a choice needs at least 2 options; question 'anger': a score needs at least 2 levels";
    await openConsole(page);
    await stubDecision(page, { status: 422, json: { detail } });
    await addQuestion(page, 1, { name: 'team', type: 'choice' });
    await addQuestion(page, 2, { name: 'anger', type: 'score' });
    await decide(page);
    await expect(page.getByRole('region', { name: 'Rejection' }).getByRole('alert')).toHaveText(detail);
  });

  const failures = [
    { how: 'fails', respond: route => route.fulfill({ status: 500, json: { detail: 'the readout returned no answer' } }), message: 'the readout returned no answer' },
    { how: 'does not respond', respond: route => route.abort(), message: 'The decider did not respond.' },
  ];
  for (const { how, respond, message } of failures) {
    test(`R3.14 — shows the failure when the decider ${how}`, async ({ page }) => {
      await openConsole(page);
      await page.route('**/v1/systemone', respond);
      await addQuestion(page, 1, { name: 'urgent' });
      await decide(page);
      await expect(page.getByRole('region', { name: 'Failure' }).getByRole('alert')).toHaveText(message);
    });
  }
});

test.describe('R5: load an example', () => {
  const loadJavaExample = page => page.getByRole('button', { name: 'Load the Java example' }).click();

  test('R5.1 — replaces the state and the questions with a request about a Java application', async ({ page }) => {
    await openConsole(page, { keepExample: true });
    await addQuestion(page, 2, { name: 'mine' });
    await loadJavaExample(page);
    await expect(page.getByLabel('State')).toHaveValue(/Java 25 order service .*OutOfMemoryError/);
    for (const [index, name] of JAVA_NAMES.entries()) {
      await expect(question(page, index + 1).getByLabel('Name', { exact: true })).toHaveValue(name);
    }
    await expect(question(page, JAVA_NAMES.length + 1)).toHaveCount(0);
  });

  test('R5.2 — gives the Java example one question of each type', async ({ page }) => {
    await openConsole(page, { keepExample: true });
    const bodies = await stubDecision(page);
    await loadJavaExample(page);
    await decide(page);
    await expect.poll(() => bodies.length).toBe(1);
    const { questions } = JSON.parse(bodies[0]);
    expect(Object.entries(questions).map(([name, { type }]) => [name, type]))
      .toEqual([['urgent', 'noul'], ['cause', 'choice'], ['severity', 'score']]);
    expect(Object.keys(questions.cause.criteria)).toEqual(['memory-leak', 'configuration', 'concurrency']);
    expect(questions.severity.criteria).toEqual(['cosmetic', 'degraded', 'outage']);
  });

  const previousOutcomes = [
    { outcome: 'answers', stub: {}, region: 'Answers' },
    { outcome: 'rejection', stub: { status: 422, json: { detail: 'state must not be empty' } }, region: 'Rejection' },
  ];
  for (const { outcome, stub, region } of previousOutcomes) {
    test(`R5.3 — removes the ${outcome} of the previous request`, async ({ page }) => {
      await openConsole(page, { keepExample: true });
      await stubDecision(page, stub);
      await decide(page);
      await expect(page.getByRole('region', { name: region, exact: true })).toBeVisible();
      await loadJavaExample(page);
      await expect(page.getByRole('region', { name: region, exact: true })).toHaveCount(0);
    });
  }
});

test.describe('R4: copy a request', () => {
  test.beforeEach(async ({ page }) => {
    await stubClipboard(page);
    await openConsole(page);
  });

  test('R4.1 — puts a curl command for the address of the console on the clipboard', async ({ page, baseURL }) => {
    await page.getByLabel('State').fill("It's urgent");
    await addQuestion(page, 1, { name: 'urgent' });
    await page.getByRole('button', { name: 'Copy as curl' }).click();
    await expect(page.getByText('The request is on the clipboard.')).toBeVisible();
    expect(await copiedTexts(page)).toEqual([
      `curl -s ${new URL(baseURL).origin}/v1/systemone -H 'content-type: application/json' `
      + `-d '{"state":"It'\\''s urgent","questions":{"urgent":{"type":"noul","instructions":""}}}'`,
    ]);
  });

  test('R4.2 — copies the same request body that a submission sends', async ({ page }) => {
    const bodies = await stubDecision(page, { json: EXAMPLE_ANSWERS });
    await fillExample(page);
    await decide(page);
    await expect(page.getByRole('region', { name: 'Answers', exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Copy as curl' }).click();
    await expect(page.getByText('The request is on the clipboard.')).toBeVisible();
    const [command] = await copiedTexts(page);
    expect(command.endsWith(` -d '${bodies[0]}'`)).toBe(true);
    expect(bodies[0]).toBe(EXAMPLE_BODY);
  });

  const nameProblems = [
    { problem: 'a question has no name', names: [''], message: 'Question 1 has no name.' },
    { problem: 'two questions carry the same name', names: ['team', 'team'], message: 'The name "team" is used by more than one question.' },
  ];
  for (const { problem, names, message } of nameProblems) {
    test(`R4.3 — copies nothing when ${problem}`, async ({ page }) => {
      for (const [index, name] of names.entries()) {
        await addQuestion(page, index + 1, { name });
      }
      await page.getByRole('button', { name: 'Copy as curl' }).click();
      await expect(page.getByRole('alert')).toHaveText(message);
      expect(await copiedTexts(page)).toEqual([]);
    });
  }
});

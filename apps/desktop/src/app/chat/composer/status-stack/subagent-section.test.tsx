import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $sessionWorktreesBySession, sessionWorktreeOwnerKey, setSessionWorktrees } from '@/store/session-worktrees'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

import { SubagentSection } from './subagent-section'

import { ComposerStatusStack } from './index'

vi.mock('@/lib/use-enter-animation', () => ({ useEnterAnimation: () => undefined }))
vi.mock('./subagent-transcript', () => ({ SubagentTranscript: () => null }))

vi.stubGlobal(
  'ResizeObserver',
  class {
    disconnect() {}
    observe() {}
    unobserve() {}
  }
)

afterEach(() => {
  cleanup()
  $subagentsBySession.set({})
  $sessionWorktreesBySession.set({})
  vi.restoreAllMocks()
})

it('shows live work only from the composer session and keeps it hidden after collapse and progress', () => {
  for (let i = 0; i < 5; i++) {
    upsertSubagent('owner', { subagent_id: `child-${i}`, goal: `Task ${i}`, status: i ? 'queued' : 'running' })
  }

  upsertSubagent('other-profile', { subagent_id: 'foreign', goal: 'Private foreign task' })
  upsertSubagent('owner', { subagent_id: 'child-0', text: 'Reading actual source' }, false, 'subagent.progress')

  const view = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )

  expect(screen.queryByText('Task 0')).toBeNull()
  expect(screen.queryByText('Private foreign task')).toBeNull()
  const header = screen.getByRole('button', { name: /5 Subagents/ })
  fireEvent.click(header)
  expect(screen.getByText('Task 0')).toBeTruthy()
  expect(screen.getByText('Reading actual source')).toBeTruthy()
  fireEvent.click(header)
  expect(screen.queryByText('Task 0')).toBeNull()
  expect(screen.queryByText('Task 4')).toBeNull()
  expect(header.getAttribute('aria-expanded')).toBe('false')
  act(() => upsertSubagent('owner', { subagent_id: 'child-0', text: 'More progress' }, false, 'subagent.progress'))
  expect(screen.queryByText('Task 0')).toBeNull()
  fireEvent.click(header)
  expect(screen.getByText('Task 0')).toBeTruthy()
  expect(screen.getByText('Task 4')).toBeTruthy()
  expect(screen.getByText('More progress')).toBeTruthy()
  view.rerender(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="empty" />
    </MemoryRouter>
  )
  expect(screen.queryByText('Task 0')).toBeNull()
})

it('collapses a single worker and its selected detail using the caret, preserving the steering draft', () => {
  upsertSubagent('owner', { subagent_id: 'child', goal: 'Single task' })

  const view = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('button', { name: /1 Subagent/ }))
  fireEvent.click(screen.getByRole('button', { name: /Single task/ }))
  expect(view.container.querySelector('[data-slot="composer-subagent-detail"]')).toBeTruthy()
  const draft = screen.getByRole('textbox')
  fireEvent.change(draft, { target: { value: 'Keep this draft' } })
  const header = screen.getByRole('button', { name: /1 Subagent/ })
  fireEvent.click(header.firstElementChild!)
  expect(screen.queryByText('Single task')).toBeNull()
  expect(view.container.querySelector('[data-slot="composer-subagent-detail"]')).toBeNull()
  expect(header.getAttribute('aria-expanded')).toBe('false')
  fireEvent.click(header)
  expect(view.container.querySelector('[data-slot="composer-subagent-detail"]')).toBeTruthy()
  expect((screen.getByRole('textbox') as HTMLInputElement).value).toBe('Keep this draft')
})

it('retires the live frame only after every child settles, without depending on the parent busy state', () => {
  upsertSubagent('owner', { subagent_id: 'child', goal: 'Live task' })
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )
  fireEvent.click(screen.getByRole('button', { name: /1 Subagent/ }))
  expect(screen.getByText('Live task')).toBeTruthy()
  act(() => upsertSubagent('owner', { subagent_id: 'child', status: 'completed' }, false, 'subagent.complete'))
  expect(screen.queryByText('Live task')).toBeNull()
})

it('reveals a truncated subagent goal on hover without disturbing the row', () => {
  vi.useFakeTimers()

  try {
    const goal = 'A subagent goal long enough that the composer rail has to ellipsize it'

    upsertSubagent('owner', { goal, status: 'running', subagent_id: 'child-long' })

    render(
      <MemoryRouter initialEntries={['/settings']}>
        <ComposerStatusStack queue={null} sessionId="owner" />
      </MemoryRouter>
    )

    fireEvent.click(screen.getByRole('button', { name: /1 Subagent/ }))

    const goalEl = screen.getByText(goal)

    Object.defineProperty(goalEl, 'scrollWidth', { configurable: true, value: 520 })
    Object.defineProperty(goalEl, 'clientWidth', { configurable: true, value: 180 })

    act(() => {
      fireEvent.pointerEnter(goalEl)
      vi.advanceTimersByTime(400)
    })

    expect(screen.getByRole('tooltip').textContent).toContain(goal)

    // The row is still the activation target under the title's tip.
    fireEvent.click(goalEl)
    expect(screen.getByRole('textbox')).toBeTruthy()
  } finally {
    vi.useRealTimers()
  }
})

it('shows the model on live and seeded shelf rows and hides the collapsed header spinner when expanded', () => {
  upsertSubagent('owner', {
    goal: 'Audit attachment staging',
    model: 'anthropic/claude-sonnet-4-6',
    status: 'running',
    subagent_id: 'child-model'
  })
  upsertSubagent(
    'owner',
    { subagent_id: 'child-model', tool_name: 'read_file', tool_preview: 'prompt_attachments.py' },
    false,
    'subagent.tool'
  )
  upsertSubagent('owner', { subagent_id: 'child-model', text: '(¬■_■) deliberating...' }, false, 'subagent.thinking')

  const { container } = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )

  const header = screen.getByRole('button', { name: /1 Subagent/ })
  expect(header.querySelector('[role="status"]')).toBeTruthy()

  fireEvent.click(header)
  expect(header.querySelector('[role="status"]')).toBeNull()

  const modelEl = container.querySelector('[data-slot="composer-subagent-model"]')
  expect(modelEl?.textContent).toBe('Sonnet 4.6')
  expect(modelEl?.getAttribute('title')).toBe('anthropic/claude-sonnet-4-6')
  expect(screen.getByText('Read File("prompt_attachments.py") · (¬■_■) deliberating...')).toBeTruthy()

  // Seeded rows also surface known models during the 0ms hydration gap.
  const seeded = render(
    <SubagentSection
      defaultCollapsed={false}
      seedCount={1}
      seedTasks={[{ goal: 'Seeded task', id: 'seed-1', model: 'openai/gpt-5', startedAt: 0, status: 'running' }]}
      sessionId={null}
    />
  )
  expect(seeded.container.querySelector('[data-slot="composer-subagent-model"]')?.textContent).toBe('GPT-5')
})

it('shows neutral quiet age alongside branch once idle and opens detail inline under the selected row', () => {
  const now = vi.spyOn(Date, 'now').mockReturnValue(200_000)

  upsertSubagent('owner', { goal: 'First child', model: 'gpt-5', status: 'running', subagent_id: 'child-a' })
  upsertSubagent(
    'owner',
    { subagent_id: 'child-a', tool_name: 'terminal', tool_preview: 'pytest' },
    false,
    'subagent.tool'
  )
  upsertSubagent('owner', { goal: 'Second child', status: 'running', subagent_id: 'child-b' })
  setSessionWorktrees(
    'owner',
    [{ branch: 'fix/subagent-shelf', path: '/tmp/wt', repo: '/tmp/repo', subagent_id: 'child-a' }],
    sessionWorktreeOwnerKey('owner')
  )

  now.mockReturnValue(245_000)

  const { container } = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('button', { name: /2 Subagents/ }))
  expect(container.querySelector('[data-slot="composer-subagent-quiet"]')?.textContent).toContain('45s')
  expect(container.querySelector('[data-slot="composer-subagent-branch"]')?.textContent).toBe('fix/subagent-shelf')

  fireEvent.click(screen.getByRole('button', { name: /First child/ }))
  const detail = container.querySelector('[data-slot="composer-subagent-detail"]')
  const rows = Array.from(container.querySelectorAll('[data-slot="composer-subagents"] .status-row'))

  expect(detail).toBeTruthy()
  expect(rows[0]!.nextElementSibling).toBe(detail)
  expect(detail!.textContent).toContain('Terminal("pytest")')
})

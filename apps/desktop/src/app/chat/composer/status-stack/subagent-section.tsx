import { type ReactNode, useState } from 'react'

import { fmtAge } from '@/app/agents'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { OverflowTip } from '@/components/ui/tooltip'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { displayModelName } from '@/lib/model-status-label'
import { useSessionSlice } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import type { SubagentPopoverTask } from '@/store/session-subagent-summary'
import { $subagentsBySession, type SubagentProgress } from '@/store/subagents'

import { SubagentControls } from './subagent-controls'
import { SubagentTranscript } from './subagent-transcript'
import { useSessionWorktrees } from './use-session-worktrees'

/** Milliseconds without a new subagent event before pausing the row spinner
 *  and surfacing the last-updated age in neutral text. */
const QUIET_IDLE_MS = 30_000

interface SubagentSectionProps {
  defaultCollapsed?: boolean
  sessionId: null | string
  /** Durable roster count for the STORED conversation, used while the live
   *  runtime slice is still empty after a session switch. */
  seedCount?: number
  /** Live roster tasks from `$sessionSubagentSummaryById` for the same gap. */
  seedTasks?: readonly SubagentPopoverTask[]
}

interface SeedRowModel {
  goal: string
  id: string
  model?: string
  startedAt: number
  status: 'queued' | 'running'
}

function seedRowModels(
  sessionId: null | string,
  seedCount: number,
  seedTasks: readonly SubagentPopoverTask[]
): SeedRowModel[] {
  const models: SeedRowModel[] = seedTasks.slice(0, seedCount).map(task => ({
    goal: task.goal,
    id: `roster-subagent:${task.id}`,
    model: task.model,
    startedAt: task.startedAt,
    status: task.status === 'queued' ? 'queued' : 'running'
  }))

  for (let index = models.length; index < seedCount; index += 1) {
    models.push({
      goal: '',
      id: `roster-subagent:${sessionId ?? 'stored'}:${index}`,
      startedAt: 0,
      status: 'running'
    })
  }

  return models
}

interface SeededSubagentSectionProps {
  defaultCollapsed?: boolean
  durableId: null | string
  runtimeBelongsToRoute: boolean
  seeded: boolean
  sessionId: null | string
  summary?: { activeCount: number; tasks: readonly SubagentPopoverTask[] }
}

/** The shelf's subagent group for the routed chat: live rows when the runtime
 *  is bound, otherwise the stored summary's roster rows paint at 0ms. */
export function SeededSubagentSection({
  defaultCollapsed,
  durableId,
  runtimeBelongsToRoute,
  seeded,
  sessionId,
  summary
}: SeededSubagentSectionProps) {
  return (
    <SubagentSection
      defaultCollapsed={defaultCollapsed}
      key={(runtimeBelongsToRoute ? sessionId : null) ?? durableId ?? 'subagents'}
      seedCount={seeded ? (summary?.activeCount ?? 0) : 0}
      seedTasks={seeded ? (summary?.tasks ?? []) : []}
      sessionId={runtimeBelongsToRoute ? sessionId : null}
    />
  )
}

/** Keep the latest concrete tool/progress line visible when a trailing
 *  thinking entry arrives so the row never loses what the child ran. */
function meaningfulSubline(item: SubagentProgress, copy: Translations['agents']): string {
  if (item.status === 'queued') {
    return copy.queued
  }

  const last = item.stream.at(-1)

  if (!last) {
    return copy.waitingActivity
  }

  if (last.kind !== 'thinking') {
    return last.text
  }

  const prevWork = item.stream.findLast(entry => entry.kind !== 'thinking')

  return prevWork ? `${prevWork.text} · ${last.text}` : last.text
}

function useLiveNowMs(active: boolean): number {
  const [nowMs, setNowMs] = useState(Date.now)
  useViewedInterval(() => setNowMs(Date.now()), 1000, active)

  return nowMs
}

function QueuedDot({ label }: { label: string }) {
  return <span aria-label={label} className="size-1.5 rounded-full border border-muted-foreground/45" />
}

function ModelChip({ model }: { model?: string }) {
  const raw = model?.trim()

  if (!raw) {
    return null
  }

  const label = displayModelName(raw)

  return (
    <span
      className="max-w-28 shrink truncate text-[0.65rem] text-(--ui-text-tertiary)"
      data-slot="composer-subagent-model"
      title={label !== raw ? raw : undefined}
    >
      {label}
    </span>
  )
}

function LiveStatusLead({ queued, updatedAt }: { queued: boolean; updatedAt: number }) {
  const { t } = useI18n()
  const nowMs = useLiveNowMs(!queued && updatedAt > 0)

  if (queued) {
    return <QueuedDot label={t.agents.queued} />
  }

  if (updatedAt > 0 && nowMs - updatedAt >= QUIET_IDLE_MS) {
    return (
      <span
        aria-label={t.agents.updatedAgo(fmtAge(updatedAt, nowMs, t.agents))}
        className="size-1.5 rounded-full bg-muted-foreground/55"
      />
    )
  }

  return <GlyphSpinner ariaLabel={t.agents.running} className="text-(--ui-purple)" spinner="braille" />
}

function ElapsedSince({ startedAt }: { startedAt: number }) {
  const nowMs = useLiveNowMs(true)

  return (
    <ActivityTimerText
      className="shrink-0 text-[0.65rem]"
      seconds={Math.max(0, Math.floor((nowMs - startedAt) / 1000))}
    />
  )
}

function LiveRowTrailing({
  branch,
  model,
  queued,
  startedAt,
  updatedAt
}: {
  branch?: string
  model?: string
  queued: boolean
  startedAt: number
  updatedAt: number
}) {
  const { t } = useI18n()
  const nowMs = useLiveNowMs(true)
  const elapsedSec = Math.max(0, Math.floor((nowMs - startedAt) / 1000))
  const quietLabel =
    !queued && updatedAt > 0 && nowMs - updatedAt >= QUIET_IDLE_MS
      ? t.agents.updatedAgo(fmtAge(updatedAt, nowMs, t.agents))
      : ''

  return (
    <span className="flex flex-col items-end gap-0.5 font-mono tabular-nums">
      <span className="flex items-baseline gap-2">
        <ModelChip model={model} />
        <ActivityTimerText className="shrink-0 text-[0.65rem]" seconds={elapsedSec} />
      </span>
      {(branch || quietLabel) && (
        <span className="flex items-baseline gap-1.5 text-[0.65rem] leading-none text-(--ui-text-tertiary)">
          {branch && (
            <span className="max-w-28 truncate text-(--ui-text-tertiary)/75" data-slot="composer-subagent-branch">
              {branch}
            </span>
          )}
          {quietLabel && <span data-slot="composer-subagent-quiet">{quietLabel}</span>}
        </span>
      )}
    </span>
  )
}

function ShelfRow({
  expanded,
  goal,
  leading,
  line,
  onActivate,
  trailing
}: {
  expanded?: boolean
  goal: string
  leading: ReactNode
  line: string
  onActivate?: () => void
  trailing?: ReactNode
}) {
  return (
    <StatusRow
      className={cn(expanded && 'bg-(--ui-row-hover-background)')}
      expanded={expanded}
      leading={leading}
      onActivate={onActivate}
      trailing={trailing}
      trailingVisible
    >
      <span className="min-w-0 flex-1">
        <OverflowTip label={goal}>
          <span className="block truncate text-xs text-(--ui-text-primary)">{goal}</span>
        </OverflowTip>
        <span className="block truncate text-[0.68rem] text-(--ui-text-tertiary)">{line}</span>
      </span>
    </StatusRow>
  )
}

function DetailMetaLine({ branch, item }: { branch?: string; item: SubagentProgress }) {
  const { t } = useI18n()
  const nowMs = useLiveNowMs(item.updatedAt > 0)

  const parts = [
    item.model?.trim() ?? '',
    item.toolCount ? t.agents.toolsCount(item.toolCount) : '',
    item.updatedAt > 0 ? t.agents.updatedAgo(fmtAge(item.updatedAt, nowMs, t.agents)) : '',
    branch ?? ''
  ].filter(Boolean)

  if (parts.length === 0) {
    return null
  }

  return <p className="min-w-0 break-words font-mono text-[0.65rem] text-(--ui-text-tertiary)">{parts.join(' · ')}</p>
}

function DetailStream({ stream }: { stream: SubagentProgress['stream'] }) {
  const { t } = useI18n()
  const visible = stream.slice(-8)
  const nowMs = useLiveNowMs(visible.some(entry => entry.at > 0))

  if (visible.length === 0) {
    return null
  }

  return (
    <div className="flex min-w-0 flex-col gap-1 font-mono text-[0.65rem]">
      {visible.map((entry, index) => (
        <div className="flex min-w-0 items-baseline justify-between gap-2" key={`${entry.kind}:${entry.at}:${index}`}>
          <span
            className={cn(
              'min-w-0 truncate',
              entry.kind === 'thinking' ? 'text-(--ui-text-tertiary)' : 'text-(--ui-text-secondary)'
            )}
          >
            {entry.kind === 'thinking' ? `… ${entry.text}` : `• ${entry.text}`}
          </span>
          {entry.kind !== 'thinking' && entry.at > 0 && (
            <span className="shrink-0 text-(--ui-text-tertiary)/75 tabular-nums">
              {fmtAge(entry.at, nowMs, t.agents)}
            </span>
          )}
        </div>
      ))}
    </div>
  )
}

/** A composer-local roster: never borrow the global Agents panel's scope. */
export function SubagentSection({ defaultCollapsed, seedCount = 0, seedTasks = [], sessionId }: SubagentSectionProps) {
  const { t } = useI18n()
  const items = useSessionSlice($subagentsBySession, sessionId)
  // The branch each child works on, from the conversation's checkout record (`session.worktrees`).
  // Polled here too: the coding row (and its chip) is hidden while the chat's own folder is no checkout.
  const worktrees = useSessionWorktrees(sessionId)
  const live = items.filter(item => item.status === 'running' || item.status === 'queued')
  const seeds = live.length === 0 && seedCount > 0 ? seedRowModels(sessionId, seedCount, seedTasks) : []
  const [selected, setSelected] = useState<string | null>(null)
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const hasLive = live.length > 0
  const count = hasLive ? live.length : seedCount

  if (count === 0) {
    return null
  }

  const branchOf = (id: string) => worktrees.findLast(row => row.subagent_id === id && row.branch)?.branch
  const openId = live.some(item => item.id === selected) ? selected : null

  return (
    <div className="composer-no-drag min-w-0" data-slot="composer-subagents">
      <StatusSection
        collapsedIndicator={
          <GlyphSpinner
            ariaLabel={
              live.some(item => item.status === 'running') || seeds.some(seed => seed.status === 'running')
                ? t.agents.running
                : t.agents.queued
            }
            className="text-(--ui-purple)"
            spinner="braille"
          />
        }
        defaultCollapsed={defaultCollapsed}
        icon={<Codicon className="text-(--ui-purple)" name="agent" size="0.8rem" />}
        label={t.statusStack.subagents(count)}
      >
        <div className="max-h-[35vh] overflow-y-auto overscroll-y-auto">
          {hasLive
            ? live.map(item => {
                const branch = branchOf(item.id) ?? undefined
                const isSelected = openId === item.id
                const queued = item.status === 'queued'

                return (
                  <div className="min-w-0" key={item.id}>
                    <ShelfRow
                      expanded={isSelected}
                      goal={item.goal}
                      leading={<LiveStatusLead queued={queued} updatedAt={item.updatedAt} />}
                      line={meaningfulSubline(item, t.agents)}
                      onActivate={() => setSelected(previous => (previous === item.id ? null : item.id))}
                      trailing={
                        <LiveRowTrailing
                          branch={branch}
                          model={item.model}
                          queued={queued}
                          startedAt={item.startedAt}
                          updatedAt={item.updatedAt}
                        />
                      }
                    />
                    {isSelected && sessionId && (
                      <div
                        className="status-subagent-detail flex min-w-0 flex-col gap-2 border-y border-border/50 bg-(--ui-row-hover-background) py-2 pr-3"
                        data-slot="composer-subagent-detail"
                      >
                        <DetailMetaLine branch={branch} item={item} />
                        {item.goal && (
                          <p className="min-w-0 text-xs leading-relaxed break-words text-(--ui-text-secondary)">
                            {item.goal}
                          </p>
                        )}
                        <SubagentControls
                          key={`${sessionId}:${item.id}`}
                          sessionId={sessionId}
                          setText={text => setDrafts(previous => ({ ...previous, [item.id]: text }))}
                          subagentId={item.id}
                          text={drafts[item.id] ?? ''}
                        />
                        <DetailStream stream={item.stream} />
                        <SubagentTranscript
                          key={`tail:${sessionId}:${item.id}`}
                          sessionId={sessionId}
                          subagentId={item.id}
                        />
                      </div>
                    )}
                  </div>
                )
              })
            : seeds.map(seed => {
                const goal = seed.goal || t.statusStack.subagent
                const queued = seed.status === 'queued'

                return (
                  <ShelfRow
                    goal={goal}
                    key={seed.id}
                    leading={
                      queued ? (
                        <QueuedDot label={t.agents.queued} />
                      ) : (
                        <GlyphSpinner ariaLabel={t.agents.running} className="text-(--ui-purple)" spinner="braille" />
                      )
                    }
                    line={queued ? t.agents.queued : t.agents.waitingActivity}
                    trailing={
                      seed.model || seed.startedAt > 0 ? (
                        <span className="flex items-baseline gap-2 font-mono tabular-nums">
                          <ModelChip model={seed.model} />
                          {seed.startedAt > 0 && <ElapsedSince startedAt={seed.startedAt} />}
                        </span>
                      ) : undefined
                    }
                  />
                )
              })}
        </div>
      </StatusSection>
    </div>
  )
}

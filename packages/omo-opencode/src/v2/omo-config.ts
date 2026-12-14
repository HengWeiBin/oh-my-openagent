import { existsSync, lstatSync, readFileSync, realpathSync } from "node:fs"
import { homedir } from "node:os"
import { dirname, join, resolve } from "node:path"
import { Model, Provider } from "@opencode/plugin"
import { parse as parseJsonc, type ParseError } from "jsonc-parser"

const DANGEROUS_KEYS = new Set(["__proto__", "prototype", "constructor"])
const MAX_PROJECT_CONFIG_DIRECTORY_DEPTH = 256
const VARIANT_SUFFIXES = new Set([
  "off",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
  "none",
])

export interface LoadOmoAgentModelsOptions {
  readonly directory?: string
  readonly homeDir?: string
  readonly env?: Record<string, string | undefined>
}

function nonEmptyString(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    Object.prototype.toString.call(value) === "[object Object]"
  )
}

function sanitizeConfigValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => sanitizeConfigValue(item))
  }
  if (!isPlainObject(value)) {
    return value
  }
  const result: Record<string, unknown> = {}
  for (const key of Object.keys(value)) {
    if (DANGEROUS_KEYS.has(key)) continue
    result[key] = sanitizeConfigValue(value[key])
  }
  return result
}

function mergeRecords(
  base: Record<string, unknown>,
  override: Record<string, unknown>,
): Record<string, unknown> {
  const result: Record<string, unknown> = { ...base }
  for (const key of Object.keys(override)) {
    if (DANGEROUS_KEYS.has(key)) continue
    const safeValue = sanitizeConfigValue(override[key])
    const existing = result[key]
    if (isPlainObject(existing) && isPlainObject(safeValue)) {
      result[key] = key === "agents" ? mergeAgentsMap(existing, safeValue) : mergeRecords(existing, safeValue)
    } else {
      result[key] = safeValue
    }
  }
  return result
}

function mergeAgentEntry(
  base: Record<string, unknown>,
  override: Record<string, unknown>,
): Record<string, unknown> {
  const merged = mergeRecords(base, override)
  const hasModel = Object.prototype.hasOwnProperty.call(override, "model")
  const hasModels = Object.prototype.hasOwnProperty.call(override, "models")
  const hasDirectRef =
    Object.prototype.hasOwnProperty.call(override, "providerID") &&
    (Object.prototype.hasOwnProperty.call(override, "id") ||
      Object.prototype.hasOwnProperty.call(override, "modelID"))

  if (hasDirectRef) {
    delete merged["model"]
    delete merged["models"]
  } else if (hasModel && !hasModels) {
    delete merged["models"]
  } else if (hasModels && !hasModel) {
    delete merged["model"]
  }

  const hasVariant = Object.prototype.hasOwnProperty.call(override, "variant")
  const hasReasoning = Object.prototype.hasOwnProperty.call(override, "reasoning")
  if (hasVariant && !hasReasoning) {
    delete merged["reasoning"]
  } else if (hasReasoning && !hasVariant) {
    delete merged["variant"]
  }

  return merged
}

function mergeAgentsMap(
  base: Record<string, unknown>,
  override: Record<string, unknown>,
): Record<string, unknown> {
  const result: Record<string, unknown> = { ...base }
  for (const agentId of Object.keys(override)) {
    if (DANGEROUS_KEYS.has(agentId)) continue
    const safeValue = sanitizeConfigValue(override[agentId])
    const existing = result[agentId]
    if (isPlainObject(existing) && isPlainObject(safeValue)) {
      result[agentId] = mergeAgentEntry(existing, safeValue)
    } else {
      result[agentId] = safeValue
    }
  }
  return result
}

function resolveHomeDir(options: LoadOmoAgentModelsOptions): string {
  const env = options.env ?? process.env
  const raw = options.homeDir ?? env["HOME"] ?? env["USERPROFILE"] ?? homedir()
  return resolve(raw)
}

function safeRealpath(targetPath: string): string {
  try {
    return realpathSync(targetPath)
  } catch {
    return targetPath
  }
}

function normalizePathForCompare(targetPath: string): string {
  const resolved = resolve(targetPath)
  return process.platform === "win32" ? resolved.toLowerCase() : resolved
}

function isSameDirectory(a: string, b: string): boolean {
  if (normalizePathForCompare(a) === normalizePathForCompare(b)) return true
  return normalizePathForCompare(safeRealpath(a)) === normalizePathForCompare(safeRealpath(b))
}

function detectUserConfigPath(homeDir: string): string | undefined {
  const omoDir = join(homeDir, ".omo")
  for (const filename of ["omo.jsonc", "omo.json"] as const) {
    const candidate = join(omoDir, filename)
    if (existsSync(candidate)) return candidate
  }
  return undefined
}

function detectProjectConfigPath(dir: string): string | undefined {
  const omoDir = join(dir, ".omo")
  try {
    const dirStat = lstatSync(omoDir)
    if (dirStat.isSymbolicLink() || !dirStat.isDirectory()) return undefined
  } catch {
    return undefined
  }

  for (const filename of ["omo.jsonc", "omo.json"] as const) {
    const candidate = join(omoDir, filename)
    try {
      const fileStat = lstatSync(candidate)
      if (!fileStat.isSymbolicLink() && fileStat.isFile()) return candidate
    } catch {
      // Missing or unreadable candidate: continue checking fallbacks.
    }
  }
  return undefined
}

export function resolveOmoConfigPaths(options: LoadOmoAgentModelsOptions = {}): string[] {
  const homeDir = resolveHomeDir(options)
  const paths: string[] = []

  const userPath = detectUserConfigPath(homeDir)
  if (userPath !== undefined) {
    paths.push(userPath)
  }

  const directory = nonEmptyString(options.directory)
  if (directory !== undefined) {
    const nearestFirst: string[] = []
    let currentDir = resolve(directory)
    for (let depth = 0; depth < MAX_PROJECT_CONFIG_DIRECTORY_DEPTH; depth += 1) {
      if (isSameDirectory(currentDir, homeDir)) break
      const projectPath = detectProjectConfigPath(currentDir)
      if (projectPath !== undefined) {
        nearestFirst.push(projectPath)
      }
      const parentDir = dirname(currentDir)
      if (parentDir === currentDir) break
      currentDir = parentDir
    }
    paths.push(...nearestFirst.reverse())
  }

  return paths
}

function profileNameFromOpenCodeConfigDir(path: string | undefined): string | undefined {
  if (path === undefined) return undefined
  const match = path.match(/(?:^|[\\/])profiles[\\/]([^\\/]+)[\\/]*$/)
  return nonEmptyString(match?.[1])
}

export function resolveOmoProfileName(
  env: Record<string, string | undefined> = process.env,
): string | undefined {
  return (
    nonEmptyString(env["OMO_PROFILE"]) ??
    nonEmptyString(env["OCX_PROFILE"]) ??
    profileNameFromOpenCodeConfigDir(env["OPENCODE_CONFIG_DIR"])
  )
}

function readJsoncObject(filePath: string): Record<string, unknown> | undefined {
  let content: string
  try {
    content = readFileSync(filePath, "utf8")
  } catch {
    return undefined
  }

  const errors: ParseError[] = []
  let parsed: unknown
  try {
    parsed = parseJsonc(content, errors, { allowTrailingComma: true })
  } catch {
    return undefined
  }

  if (errors.length > 0 || !isPlainObject(parsed)) {
    return undefined
  }

  const sanitized = sanitizeConfigValue(parsed)
  return isPlainObject(sanitized) ? sanitized : undefined
}

export function parseOmoModelRefString(
  raw: string,
  explicitVariant?: string,
): Model.Ref | undefined {
  const trimmed = raw.trim()
  if (trimmed.length === 0) return undefined

  const slashIdx = trimmed.indexOf("/")
  if (slashIdx <= 0) return undefined

  const providerID = trimmed.slice(0, slashIdx).trim()
  if (providerID.length === 0 || providerID.includes("#")) return undefined

  let rest = trimmed.slice(slashIdx + 1)
  if (rest.length === 0) return undefined

  let inlineVariant: string | undefined
  const hashIdx = rest.indexOf("#")
  if (hashIdx !== -1) {
    const afterHash = rest.slice(hashIdx + 1).trim()
    if (afterHash.length === 0 || afterHash.includes("#")) return undefined
    rest = rest.slice(0, hashIdx)
    inlineVariant = afterHash
  } else {
    const colonIdx = rest.lastIndexOf(":")
    if (colonIdx > 0) {
      const candidate = rest.slice(colonIdx + 1).trim().toLowerCase()
      if (VARIANT_SUFFIXES.has(candidate)) {
        rest = rest.slice(0, colonIdx)
        inlineVariant = candidate
      }
    }
  }

  const modelId = rest.trim()
  if (modelId.length === 0) return undefined

  const resolvedVariant = nonEmptyString(explicitVariant) ?? inlineVariant
  return {
    providerID: Provider.ID.make(providerID),
    id: Model.ID.make(modelId),
    ...(resolvedVariant !== undefined ? { variant: Model.VariantID.make(resolvedVariant) } : {}),
  }
}

function parseDirectModelRefObject(
  obj: Record<string, unknown>,
  fallbackVariant?: string,
): Model.Ref | undefined {
  const providerID = nonEmptyString(obj["providerID"])
  const id = nonEmptyString(obj["id"]) ?? nonEmptyString(obj["modelID"])
  if (providerID === undefined || id === undefined) return undefined
  const variant =
    nonEmptyString(obj["variant"]) ?? nonEmptyString(obj["reasoning"]) ?? fallbackVariant
  return {
    providerID: Provider.ID.make(providerID),
    id: Model.ID.make(id),
    ...(variant !== undefined ? { variant: Model.VariantID.make(variant) } : {}),
  }
}

function parseModelCandidate(
  candidate: unknown,
  fallbackVariant?: string,
): Model.Ref | undefined {
  if (typeof candidate === "string") {
    return parseOmoModelRefString(candidate, fallbackVariant)
  }
  if (!isPlainObject(candidate)) return undefined

  const ownVariant =
    nonEmptyString(candidate["variant"]) ??
    nonEmptyString(candidate["reasoning"]) ??
    fallbackVariant

  const direct = parseDirectModelRefObject(candidate, ownVariant)
  if (direct !== undefined) return direct

  if (typeof candidate["model"] === "string") {
    return parseOmoModelRefString(candidate["model"], ownVariant)
  }
  if (isPlainObject(candidate["model"])) {
    return parseModelCandidate(candidate["model"], ownVariant)
  }
  return undefined
}

export function parseAgentModelEntry(entry: unknown): Model.Ref | undefined {
  if (typeof entry === "string") {
    return parseOmoModelRefString(entry)
  }
  if (!isPlainObject(entry)) return undefined

  const entryVariant = nonEmptyString(entry["variant"]) ?? nonEmptyString(entry["reasoning"])

  const direct = parseDirectModelRefObject(entry, entryVariant)
  if (direct !== undefined) return direct

  if (entry["model"] !== undefined) {
    const parsed = parseModelCandidate(entry["model"], entryVariant)
    if (parsed !== undefined) return parsed
  }

  if (Array.isArray(entry["models"])) {
    for (const item of entry["models"]) {
      const parsed = parseModelCandidate(item, entryVariant)
      if (parsed !== undefined) return parsed
    }
  }

  return undefined
}

function extractAgentsRecord(container: unknown): Record<string, unknown> | undefined {
  if (!isPlainObject(container)) return undefined
  const agents = container["agents"]
  return isPlainObject(agents) ? agents : undefined
}

export function loadOmoAgentModels(
  options: LoadOmoAgentModelsOptions = {},
): Record<string, Model.Ref> {
  const paths = resolveOmoConfigPaths(options)
  let mergedDoc: Record<string, unknown> = {}

  for (const filePath of paths) {
    const doc = readJsoncObject(filePath)
    if (doc !== undefined) {
      mergedDoc = mergeRecords(mergedDoc, doc)
    }
  }

  const profileName = resolveOmoProfileName(options.env ?? process.env)
  const profilesMap = isPlainObject(mergedDoc["profiles"]) ? mergedDoc["profiles"] : undefined
  const activeProfile =
    profileName !== undefined && profilesMap !== undefined && isPlainObject(profilesMap[profileName])
      ? profilesMap[profileName]
      : undefined

  const agentLayers: Array<Record<string, unknown> | undefined> = [
    extractAgentsRecord(mergedDoc),
    extractAgentsRecord(mergedDoc["[opencode]"]),
    extractAgentsRecord(activeProfile),
    extractAgentsRecord(activeProfile?.["[opencode]"]),
  ]

  let foldedAgents: Record<string, unknown> = {}
  for (const layer of agentLayers) {
    if (layer !== undefined) {
      foldedAgents = mergeAgentsMap(foldedAgents, layer)
    }
  }

  const resolved: Record<string, Model.Ref> = {}
  for (const [agentId, entry] of Object.entries(foldedAgents)) {
    const modelRef = parseAgentModelEntry(entry)
    if (modelRef !== undefined) {
      resolved[agentId] = modelRef
    }
  }

  return resolved
}

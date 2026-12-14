import { afterEach, describe, expect, it } from "bun:test"
import { mkdtempSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { Agent, Plugin } from "@opencode/plugin"
import { registerAgents } from "./agents"
import {
  loadOmoAgentModels,
  parseAgentModelEntry,
  parseOmoModelRefString,
  resolveOmoConfigPaths,
  resolveOmoProfileName,
} from "./omo-config"

type PluginContext = Parameters<Parameters<typeof Plugin.define>[0]["setup"]>[0]

const tempDirs: string[] = []
const savedEnv = {
  HOME: process.env.HOME,
  USERPROFILE: process.env.USERPROFILE,
  OMO_PROFILE: process.env.OMO_PROFILE,
  OCX_PROFILE: process.env.OCX_PROFILE,
  OPENCODE_CONFIG_DIR: process.env.OPENCODE_CONFIG_DIR,
}

function makeTempDir(prefix = "omo-v2-config-"): string {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

function restoreEnvValue(key: keyof typeof savedEnv, value: string | undefined): void {
  if (value === undefined) {
    delete process.env[key]
  } else {
    process.env[key] = value
  }
}

afterEach(() => {
  restoreEnvValue("HOME", savedEnv.HOME)
  restoreEnvValue("USERPROFILE", savedEnv.USERPROFILE)
  restoreEnvValue("OMO_PROFILE", savedEnv.OMO_PROFILE)
  restoreEnvValue("OCX_PROFILE", savedEnv.OCX_PROFILE)
  restoreEnvValue("OPENCODE_CONFIG_DIR", savedEnv.OPENCODE_CONFIG_DIR)
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()
    if (dir !== undefined) {
      rmSync(dir, { recursive: true, force: true })
    }
  }
})

describe("omo-config model ref parsing", () => {
  it("splits on the first slash for nested provider/model ids", () => {
    const ref = parseOmoModelRefString("vllm-justin/Jaython/Qwen4-35B-A3B-FP8-Uncensored")
    expect(ref).toEqual({
      providerID: "vllm-justin",
      id: "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
    })
  })

  it("preserves leading slash in model id when double slash follows provider", () => {
    const ref = parseOmoModelRefString("vllm//Qwen3")
    expect(ref).toEqual({
      providerID: "vllm",
      id: "/Qwen3",
    })
  })

  it("preserves ollama model tag suffixes that are not reasoning levels", () => {
    expect(parseOmoModelRefString("ollama/qwen3.6:27b-256k")).toEqual({
      providerID: "ollama",
      id: "qwen3.6:27b-256k",
    })
    expect(parseOmoModelRefString("ollama/qwen3.5:122b")).toEqual({
      providerID: "ollama",
      id: "qwen3.5:122b",
    })
  })

  it("extracts trailing reasoning variant suffixes only for allowed levels", () => {
    for (const level of ["off", "minimal", "low", "medium", "high", "xhigh", "max", "none"]) {
      expect(parseOmoModelRefString(`provider/model:${level}`)).toEqual({
        providerID: "provider",
        id: "model",
        variant: level,
      })
    }
    expect(parseOmoModelRefString("ollama/qwen3.6:27b-256k:high")).toEqual({
      providerID: "ollama",
      id: "qwen3.6:27b-256k",
      variant: "high",
    })
  })

  it("extracts #variant suffix in Model.Ref style", () => {
    expect(parseOmoModelRefString("provider/model#xhigh")).toEqual({
      providerID: "provider",
      id: "model",
      variant: "xhigh",
    })
    expect(parseOmoModelRefString("ollama/qwen3.6:27b-256k#high")).toEqual({
      providerID: "ollama",
      id: "qwen3.6:27b-256k",
      variant: "high",
    })
  })

  it("rejects invalid model ref strings", () => {
    expect(parseOmoModelRefString("")).toBeUndefined()
    expect(parseOmoModelRefString("noslash")).toBeUndefined()
    expect(parseOmoModelRefString("/missing-provider")).toBeUndefined()
    expect(parseOmoModelRefString("provider/")).toBeUndefined()
    expect(parseOmoModelRefString("provider/#high")).toBeUndefined()
    expect(parseOmoModelRefString("provider/model#")).toBeUndefined()
  })

  it("parses object entries, explicit reasoning/variant overrides, models array fallback, and direct Model.Ref", () => {
    expect(
      parseAgentModelEntry({
        model: "provider/model:low",
        reasoning: "high",
      }),
    ).toEqual({
      providerID: "provider",
      id: "model",
      variant: "high",
    })

    expect(
      parseAgentModelEntry({
        model: "provider/model#low",
        variant: "xhigh",
      }),
    ).toEqual({
      providerID: "provider",
      id: "model",
      variant: "xhigh",
    })

    expect(
      parseAgentModelEntry({
        models: [
          "invalid-without-slash",
          { model: "openai/gpt-5", reasoning: "medium" },
          "anthropic/claude-opus-4",
        ],
      }),
    ).toEqual({
      providerID: "openai",
      id: "gpt-5",
      variant: "medium",
    })

    expect(
      parseAgentModelEntry({
        models: ["anthropic/claude-opus-4:high", "openai/gpt-5"],
      }),
    ).toEqual({
      providerID: "anthropic",
      id: "claude-opus-4",
      variant: "high",
    })

    expect(
      parseAgentModelEntry({
        providerID: "vllm-justin",
        modelID: "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
        variant: "medium",
      }),
    ).toEqual({
      providerID: "vllm-justin",
      id: "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
      variant: "medium",
    })

    expect(
      parseAgentModelEntry({
        providerID: "vllm-justin",
        id: "Jaython/Qwen4",
      }),
    ).toEqual({
      providerID: "vllm-justin",
      id: "Jaython/Qwen4",
    })
  })
})

describe("omo-config layers, profiles, and safety", () => {
  it("applies [opencode] over top-level, project over user, and nearest project over ancestor", () => {
    const homeDir = makeTempDir("omo-home-")
    const workspaceDir = join(homeDir, "workspace")
    const projectDir = join(workspaceDir, "sub", "app")
    mkdirSync(join(homeDir, ".omo"), { recursive: true })
    mkdirSync(join(workspaceDir, ".omo"), { recursive: true })
    mkdirSync(join(projectDir, ".omo"), { recursive: true })

    // User layer (.omo/omo.json fallback)
    writeFileSync(
      join(homeDir, ".omo", "omo.json"),
      JSON.stringify({
        agents: {
          sisyphus: { model: "user/top" },
          oracle: { model: "user/oracle-top" },
          explore: { model: "user/explore" },
        },
        "[opencode]": {
          agents: {
            oracle: { model: "user/oracle-opencode" },
          },
        },
      }),
      "utf8",
    )

    // Ancestor project layer (.omo/omo.jsonc with comments + trailing commas)
    writeFileSync(
      join(workspaceDir, ".omo", "omo.jsonc"),
      `// Workspace config
      {
        "agents": {
          "sisyphus": { "model": "workspace/sisyphus", },
          "hephaestus": { "model": "workspace/hephaestus" },
        },
      }`,
      "utf8",
    )

    // Nearest project layer
    writeFileSync(
      join(projectDir, ".omo", "omo.jsonc"),
      `{
        "[opencode]": {
          "agents": {
            "sisyphus": { "model": "vllm-justin/Jaython/Qwen4-35B-A3B-FP8-Uncensored" },
          },
        },
      }`,
      "utf8",
    )

    const paths = resolveOmoConfigPaths({ homeDir, directory: projectDir })
    expect(paths).toEqual([
      join(homeDir, ".omo", "omo.json"),
      join(workspaceDir, ".omo", "omo.jsonc"),
      join(projectDir, ".omo", "omo.jsonc"),
    ])

    const models = loadOmoAgentModels({ homeDir, directory: projectDir, env: {} })
    expect(models["sisyphus"]).toEqual({
      providerID: "vllm-justin",
      id: "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
    })
    expect(models["hephaestus"]).toEqual({
      providerID: "workspace",
      id: "hephaestus",
    })
    expect(models["oracle"]).toEqual({
      providerID: "user",
      id: "oracle-opencode",
    })
    expect(models["explore"]).toEqual({
      providerID: "user",
      id: "explore",
    })
  })

  it("stops project walk before homeDir so ~/.omo is not loaded twice as project layer", () => {
    const homeDir = makeTempDir("omo-home-stop-")
    mkdirSync(join(homeDir, ".omo"), { recursive: true })
    writeFileSync(join(homeDir, ".omo", "omo.jsonc"), `{"agents":{"sisyphus":{"model":"u/m"}}}`)

    const paths = resolveOmoConfigPaths({ homeDir, directory: homeDir })
    expect(paths).toEqual([join(homeDir, ".omo", "omo.jsonc")])
  })

  it("resolves active profile precedence and folds profile agent overrides", () => {
    expect(
      resolveOmoProfileName({
        OMO_PROFILE: "alpha",
        OCX_PROFILE: "beta",
        OPENCODE_CONFIG_DIR: "/tmp/profiles/gamma",
      }),
    ).toBe("alpha")
    expect(
      resolveOmoProfileName({
        OCX_PROFILE: "beta",
        OPENCODE_CONFIG_DIR: "/tmp/profiles/gamma",
      }),
    ).toBe("beta")
    expect(
      resolveOmoProfileName({
        OPENCODE_CONFIG_DIR: "C:\\Users\\dev\\.config\\opencode\\profiles\\gamma\\",
      }),
    ).toBe("gamma")

    const homeDir = makeTempDir("omo-profile-")
    mkdirSync(join(homeDir, ".omo"), { recursive: true })
    writeFileSync(
      join(homeDir, ".omo", "omo.jsonc"),
      JSON.stringify({
        agents: {
          sisyphus: { model: "base/top" },
          oracle: { model: "base/oracle" },
          metis: { model: "base/metis" },
        },
        "[opencode]": {
          agents: {
            sisyphus: { model: "base/opencode" },
            oracle: { model: "base/oracle-opencode" },
          },
        },
        profiles: {
          work: {
            agents: {
              sisyphus: { model: "profile/top" },
              oracle: { model: "profile/oracle-top" },
            },
            "[opencode]": {
              agents: {
                sisyphus: { model: "profile/opencode:high" },
              },
            },
          },
        },
      }),
      "utf8",
    )

    const models = loadOmoAgentModels({
      homeDir,
      env: { OMO_PROFILE: "work" },
    })
    expect(models["sisyphus"]).toEqual({
      providerID: "profile",
      id: "opencode",
      variant: "high",
    })
    expect(models["oracle"]).toEqual({
      providerID: "profile",
      id: "oracle-top",
    })
    expect(models["metis"]).toEqual({
      providerID: "base",
      id: "metis",
    })
  })

  it("handles missing or malformed JSONC without throwing and strips dangerous keys", () => {
    const homeDir = makeTempDir("omo-malformed-")
    const projectDir = makeTempDir("omo-project-")
    mkdirSync(join(homeDir, ".omo"), { recursive: true })
    mkdirSync(join(projectDir, ".omo"), { recursive: true })

    // Malformed user file
    writeFileSync(join(homeDir, ".omo", "omo.jsonc"), "{ invalid jsonc !!!", "utf8")
    // Project file with __proto__/constructor/prototype keys
    writeFileSync(
      join(projectDir, ".omo", "omo.jsonc"),
      `{
        "__proto__": { "polluted": true },
        "constructor": { "prototype": { "polluted": true } },
        "prototype": { "polluted": true },
        "agents": {
          "__proto__": { "model": "bad/proto" },
          "oracle": { "model": "ollama/qwen3.6:27b-256k" }
        }
      }`,
      "utf8",
    )

    const models = loadOmoAgentModels({ homeDir, directory: projectDir, env: {} })
    expect(Object.keys(models)).toEqual(["oracle"])
    expect(models["oracle"]).toEqual({
      providerID: "ollama",
      id: "qwen3.6:27b-256k",
    })
    expect(({} as Record<string, unknown>)["polluted"]).toBeUndefined()

    const emptyHome = makeTempDir("omo-empty-")
    expect(loadOmoAgentModels({ homeDir: emptyHome, env: {} })).toEqual({})
  })

  it("skips symlinked project .omo directories", () => {
    const homeDir = makeTempDir("omo-sym-home-")
    const targetOmo = makeTempDir("omo-sym-target-")
    const projectDir = makeTempDir("omo-sym-proj-")
    writeFileSync(
      join(targetOmo, "omo.jsonc"),
      JSON.stringify({ agents: { sisyphus: { model: "sym/model" } } }),
      "utf8",
    )

    const linkPath = join(projectDir, ".omo")
    let symlinkCreated = false
    try {
      symlinkSync(targetOmo, linkPath, process.platform === "win32" ? "junction" : "dir")
      symlinkCreated = true
    } catch {
      symlinkCreated = false
    }

    if (symlinkCreated) {
      const models = loadOmoAgentModels({ homeDir, directory: projectDir, env: {} })
      expect(models).toEqual({})
    }
  })
})

describe("registerAgents integration with omo.jsonc", () => {
  function createMockContext(directory?: string): {
    ctx: PluginContext
    agents: Map<string, Agent.Info>
    defaultAgent: () => string | undefined
  } {
    const agents = new Map<string, Agent.Info>()
    agents.set("build", {
      id: "build",
      name: "build",
      mode: "primary",
      hidden: false,
      permissions: [],
      request: { settings: {}, headers: {}, body: {} },
    } as Agent.Info)
    agents.set("plan", {
      id: "plan",
      name: "plan",
      mode: "primary",
      hidden: false,
      permissions: [],
      request: { settings: {}, headers: {}, body: {} },
    } as Agent.Info)

    let currentDefault: string | undefined

    const editor = {
      list: () => [...agents.values()],
      get: (id: string) => agents.get(id),
      default: (id: string | undefined) => {
        currentDefault = id
      },
      update: (id: string, fn: (agent: Agent.Info) => void) => {
        let existing = agents.get(id)
        if (existing === undefined) {
          existing = {
            id,
            name: id,
            mode: "primary",
            hidden: false,
            permissions: [],
            request: { settings: {}, headers: {}, body: {} },
          } as Agent.Info
          agents.set(id, existing)
        }
        fn(existing)
      },
      remove: (id: string) => {
        agents.delete(id)
      },
    }

    const ctx = {
      ...(directory !== undefined ? { location: { directory } } : {}),
      agent: {
        transform: async (fn: (ed: typeof editor) => void) => {
          fn(editor)
        },
        list: async () => ({ data: [...agents.values()] }),
      },
      rpc: {
        register: async () => ({
          dispose: async () => {},
        }),
      },
    } as unknown as PluginContext

    return {
      ctx,
      agents,
      defaultAgent: () => currentDefault,
    }
  }

  it("applies configured agent models via ctx.agent.transform and skips unknown agents", async () => {
    const homeDir = makeTempDir("omo-reg-home-")
    const projectDir = makeTempDir("omo-reg-proj-")
    process.env.HOME = homeDir
    process.env.USERPROFILE = homeDir
    delete process.env.OMO_PROFILE
    delete process.env.OCX_PROFILE
    delete process.env.OPENCODE_CONFIG_DIR

    mkdirSync(join(homeDir, ".omo"), { recursive: true })
    mkdirSync(join(projectDir, ".omo"), { recursive: true })

    writeFileSync(
      join(homeDir, ".omo", "omo.jsonc"),
      JSON.stringify({
        "[opencode]": {
          agents: {
            oracle: { model: "ollama/qwen3.6:27b-256k" },
            "unknown-legacy-agent": { model: "vllm-justin/Jaython/Qwen4-35B-A3B-FP8-Uncensored" },
          },
        },
      }),
      "utf8",
    )

    writeFileSync(
      join(projectDir, ".omo", "omo.jsonc"),
      JSON.stringify({
        "[opencode]": {
          agents: {
            sisyphus: { model: "vllm-justin/Jaython/Qwen4-35B-A3B-FP8-Uncensored" },
            hephaestus: { model: "vllm-justin/Jaython/Qwen4-35B-A3B-FP8-Uncensored", reasoning: "high" },
          },
        },
      }),
      "utf8",
    )

    const { ctx, agents, defaultAgent } = createMockContext(projectDir)
    const dispose = await registerAgents(ctx)
    await dispose()

    expect(defaultAgent()).toBe("sisyphus")
    expect(agents.get("sisyphus")?.model).toEqual({
      providerID: "vllm-justin",
      id: "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
    })
    expect(agents.get("hephaestus")?.model).toEqual({
      providerID: "vllm-justin",
      id: "Jaython/Qwen4-35B-A3B-FP8-Uncensored",
      variant: "high",
    })
    expect(agents.get("oracle")?.model).toEqual({
      providerID: "ollama",
      id: "qwen3.6:27b-256k",
    })
    expect(agents.has("unknown-legacy-agent")).toBe(false)
    expect(agents.get("build")?.hidden).toBe(true)
    expect(agents.get("plan")?.hidden).toBe(true)
  })

  it("registers agents cleanly when omo.jsonc is absent and ctx.location is undefined", async () => {
    const emptyHome = makeTempDir("omo-reg-empty-")
    process.env.HOME = emptyHome
    process.env.USERPROFILE = emptyHome
    delete process.env.OMO_PROFILE
    delete process.env.OCX_PROFILE
    delete process.env.OPENCODE_CONFIG_DIR

    const { ctx, agents, defaultAgent } = createMockContext(undefined)
    const dispose = await registerAgents(ctx)
    await dispose()

    expect(defaultAgent()).toBe("sisyphus")
    expect(agents.get("sisyphus")?.model).toBeUndefined()
    expect(agents.get("oracle")?.model).toBeUndefined()
  })
})

# ⚡ GitHub Copilot Quick Reference

## Essential Shortcuts

| Action | Mac | Windows |
|--------|-----|---------|
| Accept suggestion | `Tab` | `Tab` |
| Dismiss suggestion | `Esc` | `Esc` |
| Next suggestion | `Option + ]` | `Alt + ]` |
| Previous suggestion | `Option + [` | `Alt + [` |
| See all suggestions | `Ctrl + Enter` | `Ctrl + Enter` |
| Trigger suggestion | `Option + \` | `Alt + \` |

## Chat Shortcuts

| Action | Mac | Windows |
|--------|-----|---------|
| Open Chat panel | `Cmd + Shift + I` | `Ctrl + Shift + I` |
| **Inline Chat** | `Cmd + I` | `Ctrl + I` |
| Quick Chat | `Cmd + Shift + C` | `Ctrl + Shift + C` |

## Inline Chat Commands

| Command | What it does |
|---------|--------------|
| `/fix` | Fix bugs in selected code |
| `/doc` | Generate docstring |
| `/explain` | Explain selected code |
| `/tests` | Generate unit tests |
| `/simplify` | Simplify code |
| `/optimize` | Optimize for performance |

## Chat Context Tags

| Tag | Use for |
|-----|---------|
| `@workspace` | Questions about your entire codebase |
| `@terminal` | Terminal/command line help |
| `@vscode` | VS Code-specific questions |

## Best Practices

✅ **Write comments first** - They guide Copilot  
✅ **Use type hints** - Better suggestions  
✅ **Open related files** - More context  
✅ **Review all suggestions** - Don't trust blindly  
✅ **Be specific** - Better prompts = better code

## Custom Agents

Create at: `.github/copilot-chat/[name].md`

```markdown
# Agent Name

You are a [role].

## Context Files
- @file:path/to/doc.md

## Guidelines
1. Rule one
2. Rule two
```

## Spaces (Web)

1. Go to github.com → Copilot icon
2. Create new Space
3. Attach repos + docs
4. Ask cross-repo questions

---

*Full guide: `copilot-files/Copilot_Shortcuts.md`*


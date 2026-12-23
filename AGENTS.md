# AGENTS.md

## AI Agents for Speechain

This document tracks AI agents and assistants used in the development of the Speechain project.

## Project Instructions

The commands, architecture, and code style of this repository are described in [CLAUDE.md](CLAUDE.md). They apply to all the agents:
- Format and check the code by `black speechain/` and `ruff check --select I speechain/` before every commit
- Run `python -m pytest tests/ -v` with `SPEECHAIN_ROOT` set to the repository root
- Never load a checkpoint without `weights_only=True` unless the user gives `--trust_checkpoint`
- The files in `recipes/` and `data/` are ignored by git, so new recipes must be added by `git add -f`

## Active Agents

### GitHub Copilot
- **Purpose**: Code completion and generation
- **Usage**: Integrated in development workflow
- **License**: Commercial

## Guidelines

### Using AI Agents
- Review all AI-generated code before committing
- Ensure generated code follows project conventions
- Test AI-generated code thoroughly
- Document any significant AI contributions

### Attribution
- Mark substantial AI-generated sections in comments
- Note which agent was used when relevant
- Keep this file updated with new agents

## Privacy & Security

- Don't share sensitive data with AI agents
- Review suggestions for security vulnerabilities
- Verify licensing of generated code
- Follow project's contribution guidelines

## Future Considerations

- Evaluate new AI coding assistants
- Track effectiveness and limitations
- Update guidelines as needed

---

*Last updated: [Date]*
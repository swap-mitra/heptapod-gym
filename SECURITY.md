# Security Policy

## Supported versions

Heptapod Gym is in early development. Security fixes are made on the `main` branch only.

## Reporting a vulnerability

Please do not report security vulnerabilities through public issues.

Report them privately through GitHub: open the repository's **Security** tab and choose **Report a vulnerability**. Include a description of the issue, the steps to reproduce it, and the impact you expect.

## Scope

The server has no authentication and is meant for local or trusted networks. The mock backends use throwaway credentials and synthetic data. Reports about a client reaching anything outside its own episode are especially welcome.

A way for a model to earn reward without doing the task is a verifier bug, not a vulnerability. Please open a normal issue for it.

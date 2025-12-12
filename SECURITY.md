# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please email contact@example.com instead of using the issue tracker.

Please include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We take all security vulnerabilities seriously and will respond as quickly as possible.

## Security Best Practices

When using this project:

1. **Keep dependencies updated** - Regularly update scikit-learn, pandas, and other dependencies
2. **Validate data** - Always validate input data before using it in production
3. **Use environment variables** - Never hardcode sensitive information
4. **Run tests** - Execute the test suite before deploying changes
5. **Review code changes** - Use pull requests and code review processes

## Dependency Security

We recommend using tools like:
- `pip-audit` to check for known vulnerabilities in dependencies
- `safety` to check Python dependencies

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.0.x   | ✅        |
| < 1.0   | ❌        |

## Security Updates

Security updates will be released as patch versions (x.y.Z) to the latest minor version.

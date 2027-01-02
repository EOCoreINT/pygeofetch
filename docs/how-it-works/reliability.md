# Errors, retries and credentials

How pygeofetch behaves when something goes wrong, what it remembers, and where it keeps your logins.

## Where a failure shows up

| Stage | How you see it |
|---|---|
| Creating a query | An error at once, naming the wrong value |
| Search | The provider is left out and logged, unless you ask for `"retry"` or `"abort"` |
| Download | `status` and `error` on that scene's `DownloadResult`; the others continue |
| Optical and SAR tools | A `ProcessingResult` or an exception, depending on the tool |
| InSAR | A `ProcessingError` naming the step, or a lower quality grade if you choose `on_error="degrade"` |

An empty search result can therefore mean "no scenes" or "every provider failed". The log tells you which.

## Retries

| | Search | Download |
|---|---|---|
| Default | No retry | Three retries |
| Wait | 1 s, then 2 s, shortened by a random factor | Doubles each time, up to 60 s, shortened by a random factor |
| Never retried | A provider that is paused (see below) | A refused login |

## Pausing a provider that is down

After five failures in a row, a provider is paused for 60 seconds and calls to it fail at once. One call is then let
through. If it works, the provider is back to normal. This pattern is called a circuit breaker. It keeps a long search from
waiting on a dead service again and again.

```{raw} html
<ol class="gf-steps">
<li><b>Normal</b>Requests go through. Failures in a row are counted.</li>
<li><b>Paused</b>After five failures, requests stop immediately for 60 seconds.</li>
<li><b>Trying again</b>The next request is allowed. Success returns to normal, failure pauses again.</li>
</ol>
```

The count belongs to one client object. A new program starts with every provider in its normal state.

## What is remembered

| What | Where | How long |
|---|---|---|
| Search results | Memory | One hour, or until the program ends |
| Login sessions | Memory | Until they expire |
| Downloaded files | Your folder | Until you delete them |
| Interferograms, with `output_dir` and `resume=True` | Your folder | Reused only if the inputs, settings and method version are all the same |

## Your logins

- **Where they are.** `~/.pygeofetch/credentials.enc`. Only your user account can read it.
- **What is encrypted.** Passwords, keys, tokens and secrets, with Fernet (AES-128 with a signature). User names and provider
  names are not.
- **The key.** It is in the same folder, readable only by you. This protects a copied or shared credentials file. It does not
  protect against someone who can already read your whole account.
- **System keyring.** `PyGeoFetch(auth_backend="keyring")` uses your computer's own password store, and falls back to the
  file if there is none.
- **Environment variables** are not read for logins.

See [Authentication](../data-access/authentication.md) for the commands and [Security](../reference/security.md) for
reporting a problem. The exception classes are listed in [Error handling](../reference/error-handling.md).

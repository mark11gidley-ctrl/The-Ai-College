# Team mode: sharing the Studio with sign-in

Solo mode is the default: the Studio listens on this computer only and everything runs as you.
Team mode lets a few people use one Studio, each with their own account and role.

## Set it up

1. Add accounts. Passwords need at least 12 characters. Roles are `viewer` (look only), `trainer`
   (train, test, try, register) and `admin` (everything, including making a model live).

   ```
   python3 -m aistudio users add alice --role admin
   python3 -m aistudio users add bob --role trainer
   ```

2. Start the Studio in team mode on this computer:

   ```
   python3 -m aistudio ui --accounts
   ```

3. To let teammates on the same network reach it, add a certificate and listen on your network
   (see `docs/serving.md` for making a test certificate):

   ```
   python3 -m aistudio ui --accounts --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem
   ```

   Listening beyond this computer is refused without both team mode and HTTPS.

## How it behaves

- Every page needs sign-in. Each action runs as the signed-in person and is checked against their role.
  `.aistudio/roles.json` still wins for any name it lists, so you can raise or lower one person there.
- Five wrong passwords lock an account for 15 minutes. The sign-in page gives one message for every
  failure, so it doesn't reveal which names exist.
- Sessions last 8 hours. The cookie is HttpOnly and SameSite=Strict, and Secure over HTTPS.
- Forms carry a token tied to the person's own session, so a token from one person's page doesn't work
  for anyone else.
- Sign-ins, failed sign-ins and sign-outs go into the audit log. Passwords never do.
- `aistudio users disable NAME` ends that person's sessions at once.

Not covered: single sign-on, password reset by email, and serving on the public internet.

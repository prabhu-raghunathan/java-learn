---
title: "Profiles (@Profile and Environment Configuration)"
sidebar_position: 3
---

:::tip[TL;DR (30-Second Interview Pitch)]
A **profile** is a named environment (dev, qa, prod). Spring Boot loads `application.properties` first and then **overlays** `application-<profile>.properties` for each active profile, so the same jar connects to the right database everywhere. You choose the active profile at startup with `spring.profiles.active` (file, JVM property, environment variable or command-line argument). `@Profile("prod")` on a bean registers it only when that profile is active, and several profiles can be active together, with later ones overriding earlier ones.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [@ConditionalOnProperty](./02-conditional-on-property.md), which toggles one bean by one property.
**This page:** Spring Boot Profiling and `@Profile` (Concept && Coding lecture 10, typed slides and handwritten notes).
**Next:** [AOP: Basics and Pointcuts](../01-core-container/07-aop-basics-and-pointcuts.md), the first of two pages on Aspect-Oriented Programming.
:::

## 🧭 Start Here

An application does not run in one place. On your laptop it talks to a local database with a throw-away password; on the QA machine to a shared test database; in production to the real one. The username and password are only the simplest example: **URLs and ports, connection timeouts, request timeouts, throttle limits and retry counts** also differ by environment. Rebuilding the jar with different values for each environment would be slow and risky, because the artifact you tested would not be the artifact you ship.

Profiles solve this by keeping **one build and many configurations**. The lecture builds the idea in four steps: environment-specific property files, a setting that selects which one to load, the ways of supplying that setting at startup, and finally `@Profile`, which lets whole beans (not just values) depend on the active profile. The page ends with the shared-codebase question from the previous lecture and the limits of using profiles for it.

The implementation section simulates the layering and `@Profile` matching in plain Java, so the "which value wins" questions are answered by real output rather than by recall.

| New concept | One-line meaning |
|---|---|
| **Profile** | A named environment or variant, such as `dev`, `qa`, `prod` |
| **`application-{profile}.properties`** | The file overlaid on `application.properties` when that profile is active |
| **`spring.profiles.active`** | The property that lists the active profile(s), comma separated |
| **Default profile** | The profile named `default`, used when none is active |
| **`@Profile`** | Registers a bean only when the given profile expression is active |
| **`-Dspring-boot.run.profiles`** | The Maven plugin setting that passes the active profile to `mvn spring-boot:run` |
| **Layering** | Profile files override only the keys they define; everything else comes from the base file |

:::analogy[A wardrobe with a base outfit]
`application.properties` is your everyday outfit: it is always worn. A profile file is a jacket you add for the occasion: a raincoat for dev, a blazer for prod. The jacket only covers part of the outfit, so anything it does not change (your trousers, your shoes) still comes from the base outfit underneath.
:::

## 🔴 1. The Problem: Different Configuration per Environment

The lecture draws three machines. The **dev / local machine** connects to its database with `devUsername` and `devPassword`, the **QA / stage machine** with `qaUsername` and `qaPassword`, and **live / production** with `prodUsername` and `prodPassword`. The code is identical in all three; only the values differ. A component simply reads them with `@Value`:

```java
@Component
public class MySQLConnection {

    @Value("${username}")
    String username;

    @Value("${password}")
    String password;

    @PostConstruct
    public void init() {
        System.out.println("username: " + username + " password: " + password);
    }
}
```

Hard-coding the values would mean editing and rebuilding for every environment. Keeping three copies of `application.properties` and swapping them by hand is error-prone, and it puts production credentials in the same place as local ones. What is needed is a way for **one artifact** to pick its configuration from where it runs.

:::tip[🎯 Interview angle]
**"Why do we need profiles?"** The same application must behave differently per environment (database credentials, URLs, timeouts, retries). Profiles let one build load environment-specific configuration selected at startup, so the artifact tested in QA is the one deployed to production.
:::

## 🔴 2. Profile-Specific Property Files

Spring Boot reads `application.properties` and, for each **active profile**, also reads `application-{profile}.properties`. The profile name is whatever you put in the filename: `application-dev.properties`, `application-qa.properties`, `application-prod.properties`. The lecture's three files hold the environment values:

```properties title="application.properties (the base file)"
username=defaultUsername
password=defaultPassword
spring.profiles.active=qa
```

```properties title="application-dev.properties"
username=devUsername
password=devPassword
```

```properties title="application-qa.properties"
username=qaUsername
password=qaPassword
```

```properties title="application-prod.properties"
username=prodUsername
password=prodPassword
```

With **no** active profile the log shows `username: defaultUsername password: defaultPassword` (only the base file is read). With `spring.profiles.active=qa` Spring logs *The following 1 profile is active: "qa"* and the component prints the QA values. (Your handwritten page spells the key `spring.profile.active`; the correct name is **`spring.profiles.active`**, with an `s`, and the misspelled version is silently ignored.)

The key idea is **layering**: the profile file is loaded **on top of** the base file, and it overrides only the keys it defines. If `application-prod.properties` sets only `username`, then `password` and every other key still come from `application.properties`. That makes the base file the home of shared defaults (a timeout of 30 seconds, say) and each profile file a short list of differences.

```mermaid
flowchart TB
    A["application.properties<br/>(always loaded: shared defaults)"] --> M["Merged environment"]
    B["application-prod.properties<br/>(only if prod is active)"] -->|"overrides matching keys"| M
    C["Command line / OS environment<br/>(highest precedence)"] -->|"overrides everything"| M
    M --> D["@Value and @ConfigurationProperties read from here"]
```

:::analogy[Transparent overlays on a map]
The base file is a printed map. A profile file is a transparent sheet laid on top that redraws only a few roads. Looking down, you see the sheet where it has ink and the map everywhere else.
:::

:::tip[🎯 Interview angle]
**"How do profile property files work?"** Boot always loads `application.properties`, then overlays `application-{profile}.properties` for each active profile; the profile file overrides only the keys it defines, and anything it omits falls back to the base file. Values set on the command line or in OS environment variables override both.
:::

## 🔴 3. Choosing the Active Profile at Startup

Writing `spring.profiles.active=qa` inside `application.properties` works, but it hard-codes the choice into the artifact again, which defeats the purpose. The lecture therefore shows how to pass it **when the application starts**, so the file need not change. There are two ways in the notes.

**Way 1: a command-line setting.** Running a Spring Boot application with Maven internally invokes `mvn spring-boot:run`, and you can pass the profile as a `-D` flag:

```bash
mvn spring-boot:run -Dspring-boot.run.profiles=prod
```

The `-D` flag sets a **system property** for the Maven build (the notes call it setting an environment variable; strictly it is a system property, which the Spring Boot Maven plugin reads as its `profiles` setting). The log then shows *The following 1 profile is active: "prod"* and the component prints `prodUsername` and `prodPassword`. Running plain `mvn spring-boot:run` with no flag shows only the default values.

**Way 2: a Maven profile in `pom.xml`.** You can give names to environments in the build file and pick one with `-P`:

```xml title="pom.xml"
<profiles>
    <profile>
        <id>local</id>
        <properties>
            <spring-boot.run.profiles>dev</spring-boot.run.profiles>
        </properties>
    </profile>
    <profile>
        <id>production</id>
        <properties>
            <spring-boot.run.profiles>prod</spring-boot.run.profiles>
        </properties>
    </profile>
    <profile>
        <id>stage</id>
        <properties>
            <spring-boot.run.profiles>qa</spring-boot.run.profiles>
        </properties>
    </profile>
</profiles>
```

```bash
mvn spring-boot:run -Pproduction       # Maven profile "production" sets spring-boot.run.profiles=prod
```

Note carefully that **two different things are called "profile" here**: a *Maven profile* (`-Pproduction`, a build-time switch) and a *Spring profile* (`prod`, the runtime switch). The Maven profile merely sets the property that tells the plugin which Spring profile to activate.

Both of these are specific to `mvn spring-boot:run`. In real deployments you run the packaged jar, where the standard ways are:

| Way | Example | Note |
|---|---|---|
| Command-line argument | `java -jar app.jar --spring.profiles.active=prod` | Highest precedence |
| JVM system property | `java -Dspring.profiles.active=prod -jar app.jar` | |
| Environment variable | `SPRING_PROFILES_ACTIVE=prod` | The usual choice in containers and Kubernetes |
| Property file | `spring.profiles.active=qa` in `application.properties` | Fine for a local default, not for deployment |
| Maven plugin | `mvn spring-boot:run -Dspring-boot.run.profiles=prod` | Development convenience only |

<RuleCard name="Choose the profile outside the artifact" tag="Profiles" why="A profile baked into the jar means a different build per environment." remember="One jar, profile from outside">

Ship one artifact and supply the active profile at startup: a command-line argument or `SPRING_PROFILES_ACTIVE`. Keep real secrets (production passwords) out of files committed with the code; supply them through environment variables or a secret store, and let the profile file reference them.

</RuleCard>

:::tip[🎯 Interview angle]
**"How do you activate a profile in production?"** Without changing the jar: set `SPRING_PROFILES_ACTIVE=prod` in the environment, or pass `--spring.profiles.active=prod` (or `-Dspring.profiles.active=prod`) when starting it. `-Dspring-boot.run.profiles` is the equivalent for `mvn spring-boot:run` during development.
:::

## 🔴 4. `@Profile`: Beans That Exist Only in Some Environments

Profile files change **values**. `@Profile` changes **which beans exist**. A bean annotated `@Profile("prod")` is registered only when `prod` is among the active profiles, exactly like a condition on the profile. The lecture uses two classes, one per environment:

```java
@Component
@Profile("prod")
public class ProdMySQLConnection {
    @Value("${username}") String username;
    @Value("${password}") String password;

    @PostConstruct
    public void init() { System.out.println("Prod username: " + username + " password: " + password); }
}

@Component
@Profile("dev")
public class DevMySQLConnection { ... }              // same shape, created only for dev
```

With `spring.profiles.active=qa` (or none) **neither** bean is created. With `prod` active only the prod class is created. The notes' `@Profile("qa")` equals `qa` and `@Profile("prod")` equals `prod`; it is a name match against the active set.

**Several profiles can be active at once**, separated by commas: `spring.profiles.active=prod,qa`. Then every bean whose profile is in the set is created (the notes show both the `prod` and the `qa` connection printing at startup), and the property files are applied **in the order listed, so the later profile wins** on conflicts. With `prod,qa` the final values are the QA ones; with `qa,prod` they are the prod ones. The simulation below proves it.

`@Profile` also supports **negation and expressions**: `@Profile("!prod")` means "any time prod is not active" and `@Profile("prod & !eu")` or `@Profile("a | b")` combine profiles (parentheses are required when mixing `&` and `|`). It can be placed on a `@Component`, on a `@Bean` method, or on a `@Configuration` class to switch a group of beans together.

Finally, if **no** profile is active Spring uses the profile named **`default`**. `@Profile("default")` therefore marks beans for the "nothing configured" case, and `@Profile("!prod")` is true there as well.

:::tip[🎯 Interview angle]
**"What does @Profile do, and what happens when several profiles are active?"** It registers the bean only if the named profile (or expression) is active. Multiple active profiles are comma-separated; all matching beans are created, and for property files the later profile overrides the earlier one.
:::

## 🟠 5. Profiles for Application-Specific Beans (and Their Limits)

The lecture ends by returning to the question from the previous lecture: two applications share one common codebase, and a bean must exist in application 1 but not in application 2. The typed slides answer with `@Profile`:

```java
@Component
@Profile("app1")
public class NoSQLConnection { ... }          // in the common codebase
```

Application 1 sets `spring.profiles.active=app1` in its `application.properties` and gets the bean; application 2 sets `app2` and does not. That works. Your handwritten notes add an important qualifier that is worth keeping in your head: **`@Profile` is technically intended for environment separation**, rather than for application-specific bean creation. Using it as a per-application switch overloads the meaning of "profile", and it competes with the real environment profiles: application 1 running in production now needs `app1,prod` active.

For "this application wants this feature" the cleaner tool is the **property-driven toggle** from the previous page, because it expresses the feature rather than the identity of the application:

| Need | Prefer | Why |
|---|---|---|
| Different values and bean sets per environment | `@Profile` + `application-{profile}.properties` | That is what profiles are for |
| One application wants a feature another does not | `@ConditionalOnProperty` | Independent of the environment; named after the feature |
| Both | Combine them | Profile for the environment, conditional property for the feature |

:::tip[🎯 Interview angle]
**"Two apps share a library with a bean only one needs. How do you do it?"** Either `@Profile("app1")` with each application activating its own profile, or, more cleanly, `@ConditionalOnProperty` on the bean with a feature property each application sets. Profiles are meant for environments, so I reserve them for that and use properties for feature selection.
:::

## ⚙️ Going Deeper (Environment Internals)

### 🔴 Property precedence

Spring Boot resolves a key from several sources, from highest to lowest priority, roughly: command-line arguments, `SPRING_APPLICATION_JSON`, JVM system properties (`-D`), OS environment variables, profile-specific files outside the jar, profile-specific files inside the jar (`application-prod.properties`), base `application.properties`. This is why the same jar can be reconfigured without a rebuild: an environment variable beats the packaged file. The simulation shows the command-line value beating the QA file.

### 🟠 The `Environment` and tests

Beans can inject `Environment` and call `getActiveProfiles()`. In tests, `@ActiveProfiles("test")` on the test class activates a profile for that context, and `application-test.properties` can point at an in-memory database.

### 🟠 YAML and multi-document files

`application.yml` can hold several profiles in one file, separated by `---`, each with `spring.config.activate.on-profile: prod`. Since Spring Boot 2.4 you cannot put `spring.profiles.active` inside a profile-specific file or document, because the active set must be known before profile files are chosen.

### 🟠 Profile groups and includes

`spring.profiles.group.prod=proddb,prodmq` makes activating `prod` also activate `proddb` and `prodmq`, which keeps `@Profile` names fine-grained while giving operators one switch. `spring.profiles.include` adds profiles unconditionally from the base file.

### 🟡 Secrets and risks

Profile files committed to source control must not hold production secrets. Reference them as `password=${DB_PASSWORD}` and inject the real value from the environment or a secret manager. A typo in the profile name does not fail startup: Boot reports that the profile is active, finds no matching file, and quietly uses the defaults.

:::danger[Interview Trap: "I activated the profile but still got the default values"]
Check the property name (`spring.profiles.active`, not `spring.profile.active`), the file name (`application-prod.properties`, matching the profile exactly), where the file is on the classpath, and whether a higher-priority source (an environment variable or command-line argument) is overriding it. A wrong profile name never raises an error; the layer is simply never loaded.
:::

## 💻 Java Implementation

:::tip[Run it yourself]
Block 1 is plain Java, compiled and run on JDK 21: it re-implements layering and `@Profile` matching, so the outputs shown are real. Blocks 2 to 5 are the Spring Boot files and commands from your notes; Spring and Maven could not be downloaded in the environment used to write this page, so run them in your project and compare with the comments.
:::

### 1. Layering and profile matching, simulated

```java title="CondDemo.java (profiles)" showLineNumbers
static boolean profile(Set<String> active, String expr) {
    Set<String> eff = active.isEmpty() ? Set.of("default") : active;      // no active profile -> "default"
    return expr.startsWith("!") ? !eff.contains(expr.substring(1)) : eff.contains(expr);
}
static Properties layered(Properties base, Map<String, Properties> files, List<String> active, Properties cli) {
    Properties r = new Properties(); r.putAll(base);
    for (String a : active) if (files.containsKey(a)) r.putAll(files.get(a));   // in order: later wins
    r.putAll(cli);                                                              // command line wins over files
    return r;
}

// @Profile matching (a set of active profiles)
// active={}            -> prod:false dev:false !prod:true  default:true
// active={prod}        -> prod:true  dev:false !prod:false default:false
// active={prod, qa}    -> prod:true  dev:false !prod:false default:false

// layered configuration
// active=[]            -> username: defaultUsername password: defaultPassword
// active=[qa]          -> username: qaUsername      password: qaPassword
// active=[prod]        -> username: prodUsername    password: prodPassword
// active=[prod, qa]    -> username: qaUsername      password: qaPassword      <- later profile wins
// active=[qa, prod]    -> username: prodUsername    password: prodPassword
// active=[qa] + -Dusername=cliUser -> username: cliUser password: qaPassword  <- command line wins
// prod file sets only username     -> prodUsername / defaultPassword / timeout=30   <- the rest falls back
```

### 2. The property files

```properties title="application.properties"
username=defaultUsername
password=defaultPassword
spring.profiles.active=qa
```

```properties title="application-prod.properties"
username=prodUsername
password=prodPassword
```

### 3. A profile-bound bean

```java title="ProdMySQLConnection.java" showLineNumbers
@Component
// highlight-next-line
@Profile("prod")
public class ProdMySQLConnection {

    @Value("${username}")
    String username;

    @Value("${password}")
    String password;

    @PostConstruct
    public void init() {
        System.out.println("Prod username: " + username + " password: " + password);
    }
}
// no profile or qa active -> this bean is not created, nothing printed
// prod active             -> Prod username: prodUsername password: prodPassword
```

### 4. Choosing the profile at startup

```bash title="Ways to activate a profile" showLineNumbers
mvn spring-boot:run                                          # default values only
mvn spring-boot:run -Dspring-boot.run.profiles=prod          # The following 1 profile is active: "prod"
mvn spring-boot:run -Pproduction                             # Maven profile sets spring-boot.run.profiles=prod
java -jar app.jar --spring.profiles.active=prod              # packaged jar
SPRING_PROFILES_ACTIVE=prod java -jar app.jar                # environment variable (containers)
java -jar app.jar --spring.profiles.active=prod,qa           # several profiles; qa overrides prod
```

### 5. The shared-codebase answer and the cleaner alternative

```java title="Common codebase" showLineNumbers
@Component
@Profile("app1")
public class NoSQLConnection { ... }              // exists only when app1 is active

// Application 1: spring.profiles.active=app1   -> bean created
// Application 2: spring.profiles.active=app2   -> bean not created
```

```java title="✅ same goal, expressed as a feature" showLineNumbers
@Component
@ConditionalOnProperty(prefix = "nosqlconnection", name = "enabled", havingValue = "true")
public class NoSQLConnection { ... }              // each application sets nosqlconnection.enabled
```

## 🧪 Predict the Output

<Predict n="1" title="No active profile" output="username: defaultUsername password: defaultPassword">

```properties
# only application.properties is read; no spring.profiles.active anywhere
username=defaultUsername
password=defaultPassword
```

With no active profile Spring uses the `default` profile and loads just the base file, so the default values are printed.

</Predict>

<Predict n="2" title="Profile file overrides the base" output="username: qaUsername password: qaPassword">

```bash
java -jar app.jar --spring.profiles.active=qa
```

`application-qa.properties` is overlaid on the base file and overrides both keys.

</Predict>

<Predict n="3" title="Two profiles, order matters" output="prod,qa gives qaUsername; qa,prod gives prodUsername">

```bash
--spring.profiles.active=prod,qa
```

Profile files are applied in the listed order and later ones override earlier ones, so the last profile wins. Reversing the list reverses the winner.

</Predict>

<Predict n="4" title="A profile file that sets only one key" output="prodUsername / defaultPassword / timeout=30">

```properties
# application-prod.properties contains only: username=prodUsername
```

Layering overrides only `username`. `password` and `timeout` still come from `application.properties`, which is why shared defaults belong in the base file.

</Predict>

<Predict n="5" title="Negated profile" output="With nothing active, @Profile(!prod) is true; with prod active it is false">

```java
@Profile("!prod")
```

Without any active profile the effective set is `default`, which does not contain `prod`, so the negation holds. When `prod` is active the bean is skipped.

</Predict>

<Predict n="6" title="Command line against a profile file" output="username: cliUser password: qaPassword">

```bash
java -jar app.jar --spring.profiles.active=qa --username=cliUser
```

Command-line arguments have higher precedence than any property file, so `username` is `cliUser`, while `password` still comes from the QA file.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From environment files to profile-bound beans">
<Rung q="What is a Spring profile?">

A named environment or variant (dev, qa, prod). Activating it loads `application-{profile}.properties` over the base file and enables beans marked `@Profile` for it.

</Rung>
<Rung q="How do you choose the profile without rebuilding?">

Pass it at startup: `--spring.profiles.active=prod`, `-Dspring.profiles.active=prod` or `SPRING_PROFILES_ACTIVE=prod`; for `mvn spring-boot:run` use `-Dspring-boot.run.profiles=prod`.

</Rung>
<Rung q="What happens when two profiles are active and define the same key?">

The later profile in the list wins; the base file supplies any key neither defines.

</Rung>
<Rung q="Profiles versus @ConditionalOnProperty: which and when?">

Profiles for environment-wide differences (property files plus bean sets); conditional properties for individual feature toggles that vary independently of the environment.

</Rung>
<Rung q="How do you keep production secrets out of the repository, and what is the property precedence?">

Put placeholders such as `password=${DB_PASSWORD}` in the file and supply the value through environment variables or a secret manager. Precedence runs from command-line arguments, then system properties, then OS environment variables, then profile files, then the base file.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Production connected to the dev database]
**Symptom:** production writes test data into the development database after a deployment.
**Why:** the container started without `SPRING_PROFILES_ACTIVE`, so the base file (which pointed at the dev database) was the only configuration read; a mistyped profile name had the same effect because no error is raised.
**Fix:** set the correct profile in the deployment manifest and restart; make the base file contain safe, non-production defaults.
**Prevention:** log the active profiles at startup, fail fast if an expected profile is not active in production, and never let the default configuration point at a real database.
:::

:::incident[Wrong password wins when two profiles are active]
**Symptom:** the service starts with `prod,qa` after a copy-paste and authenticates against the QA database.
**Why:** later profiles override earlier ones, so `application-qa.properties` replaced the production values.
**Fix:** activate only the profile you intend, or order the list so the intended one is last.
**Prevention:** use profile groups (`spring.profiles.group.prod=...`) so operators activate a single profile name, and review combined profiles in code review.
:::

:::incident[Secrets committed in application-prod.properties]
**Symptom:** a security scan finds production credentials in the Git history.
**Why:** the profile file was used to store real values because "the profile keeps them out of dev".
**Fix:** rotate the credentials, replace values with `${ENV_VAR}` placeholders, and load the secrets from the environment or a vault.
**Prevention:** treat profile files as configuration structure, not storage for secrets; add a secret-scanning check to CI.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"How do you manage different configuration for dev, QA and production in Spring Boot?"** Profile-specific property files (`application-{profile}.properties`) layered over `application.properties`, with the profile selected at startup through `spring.profiles.active` (argument, system property or `SPRING_PROFILES_ACTIVE`), and `@Profile` for beans that should exist only in certain environments.
:::

- **The key is `spring.profiles.active`** (plural). The singular form is ignored silently.
- **Profile files override only the keys they define.** The rest comes from the base file.
- **Multiple profiles:** comma separated, later wins on conflicts.
- **No active profile means the `default` profile.**
- **Command-line and environment values beat files.**
- **`-Dspring-boot.run.profiles` works only with `mvn spring-boot:run`;** for a jar use `--spring.profiles.active`.
- **A Maven profile (`-P`) is not a Spring profile;** it only sets the property the plugin reads.
- **A wrong profile name does not fail startup.** It silently loads nothing.
- **Do not store secrets in profile files.**
- **`@Profile` is meant for environments;** use properties for per-application feature choices.
- **`spring.profiles.active` cannot be set inside a profile-specific file** (Spring Boot 2.4 and later).

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Property files**
- 🔴 `application.properties` is always loaded; `application-{profile}.properties` is overlaid for each active profile and overrides only its own keys.
- 🔴 Activate with `spring.profiles.active=...` (correct spelling, plural `profiles`).
- 🟠 With no active profile the profile is `default`.

**Choosing the profile**
- 🔴 Prefer startup-time sources: `--spring.profiles.active=prod`, `-D...`, `SPRING_PROFILES_ACTIVE`; precedence: command line, system properties, environment variables, profile files, base file.
- 🟠 `mvn spring-boot:run -Dspring-boot.run.profiles=prod` and `-Pproduction` (a Maven profile that sets that property) are development conveniences.

**`@Profile`**
- 🔴 Creates the bean only when its profile is active; supports `!` and `&` / `|` expressions; works on components, `@Bean` methods and configuration classes.
- 🔴 Several active profiles: comma separated, later wins for properties, all matching beans are created.
- 🟠 Per-application beans: `@Profile("app1")` works, but profiles are meant for environments; prefer `@ConditionalOnProperty`.
- 🟡 Keep secrets out of profile files; use groups (`spring.profiles.group.*`), and `@ActiveProfiles` in tests.

:::speak[How do you handle different configuration per environment in Spring Boot?]
I use profiles. The common settings live in application dot properties, and each environment has its own file named application dash profile dot properties, for example dev, qa and prod. Boot always loads the base file and then overlays the file for each active profile, and the profile file overrides only the keys it defines, so shared defaults stay in one place. I select the profile when the application starts, never in the jar: spring dot profiles dot active as a command-line argument, or the SPRING PROFILES ACTIVE environment variable in containers. With Maven during development it is dash D spring-boot dot run dot profiles. Several profiles can be active at once, comma separated, and the later one wins on conflicts. For beans, I annotate them with Profile so they exist only in certain environments, and I can negate or combine profiles. Command-line and environment values beat the files, which is what lets one artifact be reconfigured without a rebuild. Two cautions: a misspelled profile name or property key fails silently and falls back to defaults, and production secrets should come from the environment or a vault, not from a committed profile file.
:::

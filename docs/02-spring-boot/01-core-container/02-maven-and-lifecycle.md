---
title: "Maven and Its Lifecycle"
sidebar_position: 2
---

:::tip[TL;DR (30-Second Interview Pitch)]
**Maven** is a build and dependency-management tool driven by one declarative file, the **POM** (`pom.xml`). It standardises the project layout (`src/main/java`, `src/test/java`), downloads dependencies from repositories, and runs a fixed **build lifecycle**: `validate → compile → test → package → verify → install → deploy`. Running any phase runs every earlier phase first, and each phase does its work by calling **plugin goals** bound to it (compiler, surefire, jar, install, deploy).
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Introduction, Setup & Layered Architecture](./01-introduction-and-setup.md), which generated the project whose `pom.xml` we now read in detail.
**This page:** Maven (Concept && Coding lecture 3): the POM, the standard layout, every lifecycle phase, local and remote repositories.
**Next:** [Controller-Layer Annotations](./03-annotations.md).
:::

## 🧭 Start Here

Every Java project needs the same chores: compile the sources, find the libraries they depend on, run the tests, package the result into a JAR or WAR, and sometimes publish it so other projects can use it. Doing this by hand means long `javac` command lines and a `lib/` folder of JARs that somebody copied from somewhere. A **build tool** automates all of it, and in the Spring ecosystem the default build tool is **Maven** (Gradle is the common alternative).

The idea that makes Maven different from the older tool it replaced, **Ant**, is that you describe **what** your project *is* (its name, version, dependencies, packaging) rather than **how** to build it. Maven already knows how: it has a fixed sequence of steps called the **build lifecycle**, and every step is carried out by a **plugin**. If you follow its conventions (source code in `src/main/java`, tests in `src/test/java`) you write almost no build logic at all. That is *convention over configuration*, the same philosophy you met in Spring Boot, and it is why a Boot `pom.xml` is only about forty lines long.

This page is organised in the order you meet things in practice. First what Maven is and how it compares with Ant, then the folder layout it expects, then the anatomy of `pom.xml`. Then comes the heart of the topic, the lifecycle: the phases and their order, followed by a walk through each phase with the command you type and what appears on disk. Finally, where the packaged JAR goes when you `install` it (your local repository) and when you `deploy` it (a remote repository).

| New concept | One-line meaning |
|---|---|
| **POM (Project Object Model)** | The `pom.xml` file that describes the project: coordinates, dependencies, plugins, packaging |
| **Coordinates (GAV)** | `groupId` + `artifactId` + `version`, the unique address of an artifact |
| **Artifact** | A build output (JAR/WAR) or a dependency, identified by its coordinates |
| **Repository** | A store of artifacts: *local* (`~/.m2/repository`), *central* (public), or a *remote* company repository |
| **Lifecycle** | An ordered list of phases; Maven ships three: `clean`, `default` (build) and `site` |
| **Phase** | One step of a lifecycle, such as `compile` or `package` |
| **Plugin / goal** | A plugin is a tool (compiler, surefire); a goal is one action it can perform (`compiler:compile`) |
| **Super POM / parent POM** | The POM every project inherits defaults from; Boot projects inherit `spring-boot-starter-parent` |
| **`settings.xml`** | Per-user Maven configuration: local repository path, credentials, mirrors |
| **Maven Wrapper (`mvnw`)** | A script that downloads and runs the right Maven version so nobody needs a global install |

:::analogy[A recipe card versus a cooking class]
Ant is a cooking class where you tell the cook every move: "take the pan, add oil, heat for two minutes". Maven is an order slip that says "pasta carbonara, serves four". The kitchen already knows the standard procedure (the lifecycle) and which station does each step (the plugins); you only list the ingredients (the dependencies) and any special request.
:::

## 🔴 1. What Maven Is, and How It Replaced Ant

Maven is a **project management tool**: it takes care of build generation, dependency resolution and documentation, and it does so through a single descriptor, the **Project Object Model**. When you type `mvn <something>`, Maven looks for a file called `pom.xml` in the current directory and reads all its configuration from there. If it does not find one it stops, which is why every Maven command must be run from the project root (or you must pass `-f path/to/pom.xml`).

To appreciate why this was a big step, look at **Ant**, which was popular before Maven. In Ant you must tell the tool both *what* to do and *how* to do it. A "compile" target names the compiler task, the destination directory and the source path explicitly, and you repeat that kind of boilerplate in every project. Ant also has no idea what a dependency is: you download JARs yourself and point the build at them.

```xml title="Ant: you spell out the how (from your notes)" showLineNumbers
<project default="compile">
    <target name="compile">
        <!-- some other properties here -->
        <javac destdir="{provide your destination directory}">
            <src>
                <pathelement location="src/main/java"/>
            </src>
            <!-- some other properties here -->
        </javac>
    </target>
</project>
```

In Maven the equivalent of that whole file is nothing: the `compile` phase already knows to run the compiler plugin over `src/main/java` and write to `target/classes`. You only add configuration when you want something *different* from the convention.

| Concern | Ant | Maven |
|---|---|---|
| Style | **Imperative**: you script each step | **Declarative**: you describe the project; the lifecycle is built in |
| Project layout | You define it per project | Standard layout assumed (`src/main/java`, `src/test/java`) |
| Dependencies | Manual JAR management (or the add-on Ivy) | Built in: declared by coordinates, downloaded and cached automatically |
| Reuse between projects | Copy and paste build files | Inheritance (parent POM) and plugins |
| Build file size | Grows with every task | Small, because conventions fill the gaps |

:::tip[🎯 Interview angle]
**"What is Maven and how is it different from Ant?"** Maven is a project and dependency management tool configured by a declarative POM; it provides a standard layout and a fixed build lifecycle executed by plugins, and it resolves and downloads dependencies automatically. Ant is imperative: you must script the *what* and the *how* of every step and manage JARs yourself. Maven trades flexibility for convention, which is why builds are shorter and more uniform.
:::

## 🔴 2. The Standard Directory Layout

Maven's conventions begin with where files live. Because every Maven project uses the same layout, any developer (and any plugin) can open an unfamiliar project and know where the production code, the tests and the configuration are. The generated Spring Boot project from the previous page already follows it.

```text title="The layout Maven expects"
learningspringboot                      <- your application (artifactId)
├── pom.xml                             <- the descriptor Maven reads first
└── src
    ├── main
    │   ├── java
    │   │   └── com/conceptandcoding        <- company (groupId) as packages
    │   │       └── learningspringboot      <- application name
    │   │           └── Application.java
    │   └── resources                       <- application.properties, static files
    └── test
        └── java
            └── com/conceptandcoding/learningspringboot
                └── ApplicationTest.java
```

Two source roots matter. Code under `src/main/java` is compiled into `target/classes` and ends up in the final JAR. Code under `src/test/java` is compiled into `target/test-classes`, is visible only while testing (its dependencies use `test` scope) and is **never packaged**. Everything Maven generates goes into a single `target/` folder, which is why deleting `target/` (or running `mvn clean`) is always a safe way to start over, and why `target/` belongs in `.gitignore`.

The package structure inside `src/main/java` mirrors the coordinates: the `groupId` (`com.conceptandcoding`) becomes the root package and the `artifactId` (`learningspringboot`) the next level. Spring Boot adds a requirement on top of Maven's: the class with `@SpringBootApplication` should sit at that root so component scanning finds everything below it, as the previous page explained.

:::tip[🎯 Interview angle]
**"Where do source and test code go in a Maven project, and what happens to each?"** Production code goes in `src/main/java` and resources in `src/main/resources`; they compile to `target/classes` and are packaged. Tests go in `src/test/java`, compile to `target/test-classes`, run during the `test` phase and are never packaged. All build output goes under `target/`.
:::

## 🔴 3. The POM: Anatomy of `pom.xml`

The POM is an XML document whose root is `<project>`. Reading a Boot `pom.xml` top to bottom, each block has a specific job, and interviewers regularly ask you to explain them.

| Block | What it does |
|---|---|
| `xmlns` / `xsi:schemaLocation` | Names the XML schema so the file can be validated; it ensures the POM follows the structure and version Maven defines |
| `<parent>` | Inherits configuration from another POM. Boot projects inherit `spring-boot-starter-parent`. If you declare no parent, Maven implicitly inherits from the built-in **Super POM** |
| `<groupId>`, `<artifactId>`, `<version>` | The project's **coordinates (GAV)**: the unique identifier of this artifact |
| `<properties>` | Key-value pairs you can reference anywhere as `${name}`, e.g. `java.version` |
| `<repositories>` | Extra places Maven should look for dependencies (Maven Central is always searched by default) |
| `<dependencies>` | The libraries your project needs, each by coordinates and optional `scope` |
| `<build><plugins>` | Plugins to configure or add to the lifecycle, such as `spring-boot-maven-plugin` |

**Coordinates** deserve special attention. The `groupId` is the organisation (reverse domain), the `artifactId` the project name, the `version` the release. A version ending in `-SNAPSHOT` (as in `0.0.1-SNAPSHOT`) marks work in progress: Maven treats it as a moving target and may re-check remote repositories for newer builds, whereas a release version such as `1.2.0` is immutable once published.

**Dependencies** are declared by coordinates, and Maven downloads the JAR plus *its* dependencies (the **transitive dependencies**) automatically. That is why adding one `spring-boot-starter-web` brings in Spring MVC, Tomcat and Jackson without you listing them. A dependency's **scope** controls where it is on the classpath:

| Scope | Compile classpath | Test classpath | Packaged in the JAR/WAR | Typical use |
|---|---|---|---|---|
| `compile` (default) | yes | yes | yes | Spring, Jackson, your libraries |
| `provided` | yes | yes | no | Servlet API when an external container supplies it |
| `runtime` | no | yes | yes | JDBC driver needed only at run time |
| `test` | no | yes | no | JUnit, Mockito, `spring-boot-starter-test` |

The `<parent>` mechanism is how `spring-boot-starter-parent` can give you tested, mutually compatible versions: it inherits from `spring-boot-dependencies`, a **BOM (bill of materials)** that pins the version of every library Boot supports. That is why you write `spring-boot-starter-web` with **no `<version>`** in a Boot project.

:::analogy[Postal addresses]
Coordinates are a postal address: groupId is the city, artifactId the street, version the house number. With the full address Maven (the courier) can find the exact package in any repository warehouse in the world, and it will fetch everything that package itself needs delivered with it.
:::

:::tip[🎯 Interview angle]
**"What are the Maven coordinates, and what does the parent POM do?"** Coordinates are `groupId`, `artifactId` and `version`, which uniquely identify an artifact. The parent POM supplies inherited configuration: in Spring Boot it provides a BOM of compatible dependency versions, default plugin settings and the Java level, so most dependencies need no version tag. Without an explicit parent, every POM inherits from Maven's built-in Super POM.
:::

## 🔴 4. The Build Lifecycle: Phases and Goals

This is the most important idea on the page. Maven's build is not a free-form script; it is a **lifecycle**, an ordered list of **phases**. The default lifecycle used for building contains (in the simplified form every interview expects) seven phases.

```mermaid
flowchart LR
    V["validate<br/>check project structure"] --> C["compile<br/>compile source code"]
    C --> T["test<br/>run unit tests"]
    T --> P["package<br/>create JAR or WAR"]
    P --> VE["verify<br/>check package integrity"]
    VE --> I["install<br/>copy to local repository"]
    I --> D["deploy<br/>publish to remote repository"]
```

The rule that governs everything is this: **running a phase runs every earlier phase first, in order, and then that phase.** `mvn package` therefore performs validate, compile and test before it builds the JAR. If compilation fails, nothing after it happens, and if a single test fails, no JAR is produced. This is what makes the lifecycle a safety net, and why `mvn package` is a stronger statement than `mvn compile`.

A phase itself does no work. Each phase is just a named slot, and the work is done by **plugin goals bound to it**. A *plugin* is a tool (the compiler plugin, the surefire plugin) and a *goal* is one specific action of that plugin, written `plugin:goal`. When you run a phase, Maven executes every goal bound to that phase, in the order they were declared. For a standard JAR project the bindings are built in:

| Phase | Default goal(s) bound to it | What it does |
|---|---|---|
| `process-resources` (inside the build, before compile) | `resources:resources` | Copies `src/main/resources` into `target/classes` |
| `compile` | `compiler:compile` | Compiles `src/main/java` into `target/classes` |
| `process-test-resources`, `test-compile` | `resources:testResources`, `compiler:testCompile` | Copies test resources and compiles `src/test/java` |
| `test` | `surefire:test` | Runs the unit tests |
| `package` | `jar:jar` (for `jar` packaging) | Builds the JAR |
| `install` | `install:install` | Copies the artifact into the local repository |
| `deploy` | `deploy:deploy` | Uploads the artifact to a remote repository |

You can see this table in the build log from your own run: lines like `resources:3.3.1:resources (default-resources)`, then `compiler:3.11.0:compile (default-compile)`, `resources:3.3.1:testResources`, `compiler:3.11.0:testCompile` and `surefire:3.1.2:test (default-test)`. Each line is `plugin:version:goal (execution-id)`. The extra steps you see (resources, testCompile) are not extra phases in the seven-phase picture; they are goals bound to the finer-grained phases Maven runs in between.

Because phases are slots, you can **bind your own goals to them** through the `<build><plugins>` element. If you want a code-style check before compilation, you add the Checkstyle plugin and bind its `check` goal to `validate`. When several goals are bound to the same phase they run one after the other, in the order the plugins appear in the POM, and a failure stops the build.

Maven ships **three** lifecycles, not one. `default` is the one above. `clean` has a single useful phase, `clean`, which deletes the `target` folder. `site` generates project documentation. They are independent, so you combine them on one command line: `mvn clean package` first wipes `target/`, then runs the default lifecycle up to `package`. Note that `package` alone never cleans, which is why stale files from a previous build can survive.

<RuleCard name="Phase versus goal" tag="Maven core rule" why="Confusing the two is the most common Maven interview mistake." remember="Phases are slots, goals do work">

A **phase** (`mvn package`) runs itself and every earlier phase of the lifecycle. A **goal** (`mvn compiler:compile`) runs just that single plugin action, with **no** earlier phases at all. So `mvn compiler:compile` on a fresh project compiles the classes but does not copy resources, and `mvn surefire:test` fails if nothing is compiled yet.

</RuleCard>

:::tip[🎯 Interview angle]
**"Explain the Maven build lifecycle. What happens when you run mvn package?"** The default lifecycle has the phases validate, compile, test, package, verify, install and deploy. Running a phase executes all earlier phases first, so `mvn package` validates, compiles, runs the unit tests and then builds the JAR or WAR. Each phase runs the plugin goals bound to it (compiler, surefire, jar). Separately, the `clean` lifecycle deletes `target/`, so `mvn clean package` gives a fresh build.
:::

## 🔴 5. validate, compile and test

These first three phases protect the build: check the project, turn source into bytecode, prove the bytecode works. Each is shown with the command you run and what you should see.

### 🔴 validate (`mvn validate`)

`validate` checks that the project is correct and all the information needed for the build is available: the POM is well-formed, required properties exist and the structure is as expected. Maven's own `validate` does little by default, but it is the natural place to attach **extra checks that must pass before anything is compiled**. The example from the notes binds the Checkstyle plugin's `check` goal to the `validate` phase with the `<build>` element: after that, `mvn validate` (and every later phase) fails fast if the code style is violated, before any time is spent compiling.

### 🔴 compile (`mvn compile`)

`mvn compile` runs validate, then compiles the code in `src/main/java` and puts the `.class` files under `${project.basedir}/target/classes`. The log from your run shows the two steps: the resources plugin copies `application.properties` from `src/main/resources` into `target/classes`, then the compiler plugin reports that changes were detected and compiles the 7 source files with `javac` for release 17 into `target/classes`. Maven is incremental: when nothing changed it prints `Nothing to compile - all classes are up to date`, which you will see in every later log.

Your IDE screenshot makes the effect concrete: before `mvn compile` the project has only `src/` (with the Controller, DTO, Entity, Repository and Service packages and the application class); afterwards a new `target/` folder appears containing `classes/` with the same package tree compiled, plus `application.properties` copied alongside.

### 🔴 test (`mvn test`)

`mvn test` runs validate and compile, compiles the test sources, and then runs the unit tests with the **Surefire** plugin (`surefire:test`). Surefire discovers tests by naming convention (classes named `*Test`, `Test*`, `*Tests` or `*TestCase`) and runs them on the JUnit Platform. In the notes the generated `SpringbootApplicationTests` class has a single `@Test void contextLoads()`; because it is annotated `@SpringBootTest`, Surefire starts the whole Spring context (you can see the Spring Boot banner and the `Started ... Tests` line in the log), prints the test's own `System.out` line and finishes with `Tests run: 1, Failures: 0, Errors: 0, Skipped: 0`.

This is also where the safety net bites: **if any test fails, the build stops** and no JAR is produced. That is deliberate, and it is exactly why `-DskipTests` should be an emergency tool rather than a habit.

| Command | Phases that run | Output created |
|---|---|---|
| `mvn validate` | validate | nothing |
| `mvn compile` | validate, compile | `target/classes` |
| `mvn test` | validate, compile, test | `target/test-classes`, `target/surefire-reports` |

:::tip[🎯 Interview angle]
**"What does mvn test do, and what happens if a test fails?"** It runs validate and compile, compiles the test sources, then Surefire runs the tests found by naming convention. A failing test fails the phase and stops the build, so later phases (package, install, deploy) never run. That is how Maven stops broken code from being packaged or published.
:::

## 🔴 6. package and verify

### 🔴 package (`mvn package`)

`mvn package` completes validate, compile and test and *then* builds the distributable artifact: a **JAR** or **WAR**, according to the `<packaging>` of the POM (Initializr's `Jar` choice from the previous page). The log ends with a `jar:jar` line reporting the path of the file, `target/learningspringboot-0.0.1-SNAPSHOT.jar`. Compare your two IDE screenshots: before `package` the `target` folder has only `classes` and generated sources; after it, the JAR appears next to `maven-archiver` and `surefire-reports`.

You will notice **two** files, `learningspringboot-0.0.1-SNAPSHOT.jar` and `learningspringboot-0.0.1-SNAPSHOT.jar.original`. That is the `spring-boot-maven-plugin` at work. It runs its `repackage` goal after the standard JAR is built: the plain JAR Maven made is renamed to `.jar.original` (it contains only your classes), and the file with the real name becomes an **executable fat JAR** containing your classes, every dependency and Spring Boot's launcher. This is what makes `java -jar target/learningspringboot-0.0.1-SNAPSHOT.jar` work with no external server, the "embedded Tomcat, run a JAR" promise from the first page.

### 🟠 verify (`mvn verify`)

`verify` runs after `package` and checks that the package is valid and meets quality criteria. By default it does little, but like `validate` it is a hook for extra checks: **static code analysis**, **checksum verification** and, importantly, **integration tests** (the Failsafe plugin is designed to run in this phase, so slow tests that need the packaged app do not slow down `mvn test`).

The notes' example attaches **PMD**, a source code analyser, to `verify` through the `<build>` element. PMD finds unused variables, unused imports, empty catch blocks, unused objects and duplicated code. With it bound to `verify`, a build that compiles and passes its tests can still fail the quality gate, and that failure happens before anything is installed or deployed.

:::tip[🎯 Interview angle]
**"What is the difference between package and verify, and why is there a spring-boot .jar.original file?"** `package` builds the JAR or WAR; `verify` runs after it to check quality and integrity (static analysis such as PMD, integration tests, checksums). The `.original` file is the plain Maven JAR that the Spring Boot plugin renamed when it repackaged the artifact into an executable fat JAR with dependencies and the launcher.
:::

## 🔴 7. install and deploy: Local and Remote Repositories

A repository is simply a folder structure organised by coordinates, where artifacts are stored and fetched. Maven uses three kinds, and the last two phases of the lifecycle are about moving your artifact between them.

```mermaid
flowchart TB
    SRC["Your project<br/>(target/*.jar)"] -->|"mvn install"| LOCAL["Local repository<br/>~/.m2/repository"]
    LOCAL -->|"mvn deploy"| REMOTE["Remote repository<br/>company Nexus / Artifactory / Central"]
    CENTRAL["Maven Central<br/>public repository"] -->|"download dependencies"| LOCAL
    REMOTE -->|"teammates download"| TEAM["Other developers and CI"]
```

### 🔴 install (`mvn install`)

`install` runs everything up to `verify` and then copies the artifact into your **local repository**, typically `~/.m2/repository` in your user home directory. The same folder is where Maven caches every dependency it downloads, which is why the second build of any project is faster. The location is configurable in `settings.xml` (inside the `.m2` folder) through `<localRepository>`, whose default is `${user.home}/.m2/repository`.

Inside the repository the artifact is stored by coordinates, exactly as your folder diagram shows: the groupId becomes folders (`com/conceptandcoding`), then the artifactId (`learningspringboot`), then the version folder (`0.0.1-SNAPSHOT`), containing the JAR, a `.pom` copy and `maven-metadata` files. The point of `install` is that **another project on your machine can now declare your artifact as a dependency**, which is how multi-module and library development works without publishing anything.

### 🔴 deploy (`mvn deploy`)

`deploy` runs everything up to `install` and then uploads the artifact to a **remote repository** so that teammates and CI servers can use it. Maven must know *where* and *with which credentials*, and those two facts live in two different files on purpose:

| File | Contents | Why here |
|---|---|---|
| `pom.xml` (project) | `<distributionManagement><repository>` with an `<id>` and a `<url>` | The destination is a property of the project and is shared through version control |
| `settings.xml` (user) | `<servers><server>` with the **same `<id>`**, plus `<username>` and `<password>` | Credentials are personal and must never be committed |

The link between the two is the **matching `id`**: Maven reads the URL from the POM's repository entry and looks up credentials in `settings.xml` for the server with that id. If you run `mvn deploy` **without** defining a remote repository, the build runs through install and then fails at the deploy goal with an error saying the repository element was not specified in the POM inside the `distributionManagement` element (your notes show this failure in the log). The fix is exactly the `distributionManagement` block.

:::danger[Interview Trap: "deploy" to Maven Central is not a plain URL]
The notes suggest deploying to `https://repo.maven.apache.org/maven2` and say no credentials are needed because it is public. That URL is the **read** endpoint of Maven Central; being public to download does not make it open to upload. Publishing to Central requires an account on the Sonatype Central Portal, signed artifacts (GPG), complete POM metadata and credentials in `settings.xml`. For learning, deploy to a private repository (Nexus, Artifactory, GitHub Packages) or to a local `file:///` URL. Also note that **`mvn deploy` is not how a Spring Boot application is deployed to a server**: it publishes the artifact; you still run the JAR or container yourself.
:::

:::tip[🎯 Interview angle]
**"What is the difference between mvn install and mvn deploy?"** `install` copies the artifact into the local repository (`~/.m2/repository`) so other projects on the same machine can use it. `deploy` uploads it to a remote repository (Nexus, Artifactory, Central) so the whole team can. Deploy needs `distributionManagement` in the POM and matching credentials in `settings.xml`; without the repository configuration the deploy phase fails.
:::

## ⚙️ Going Deeper (Maven Internals)

### 🟠 The full default lifecycle

The seven phases are a simplification. The real default lifecycle has 23, and the ones in between are where plugins attach. In order, the useful ones are `validate`, `initialize`, `generate-sources`, `process-sources`, `generate-resources`, `process-resources`, `compile`, `process-classes`, `generate-test-sources`, `process-test-resources`, `test-compile`, `process-test-classes`, `test`, `prepare-package`, `package`, `pre-integration-test`, `integration-test`, `post-integration-test`, `verify`, `install` and `deploy`. This is why your log shows resources being copied between validate and compile: `resources:resources` is bound to `process-resources`.

### 🟠 Dependency mediation and transitive dependencies

When two paths bring in different versions of the same library, Maven picks the one **nearest to your project in the dependency tree** (and the first declared on a tie). A `dependencyManagement` section, or the Boot BOM, overrides this by pinning versions centrally. `mvn dependency:tree` prints the resolved tree and is the first tool to reach for when you see `NoSuchMethodError` caused by a version clash; `<exclusions>` removes an unwanted transitive dependency.

### 🟠 The effective POM

What Maven actually uses is not your file but the **effective POM**: the Super POM, then the parent chain, then your POM merged on top. `mvn help:effective-pom` prints it, and it is how you find out where a surprise setting (the Java level, a plugin version) really comes from.

### 🟠 Skipping tests: two different flags

`-DskipTests` compiles the tests but does not run them (the test phase still executes and Surefire reports that tests are skipped). `-Dmaven.test.skip=true` skips **both** compiling and running them. Use the first when you want to keep the test classes up to date; the second also avoids needing test dependencies.

### 🟠 Maven Wrapper and useful flags

`mvnw` / `mvnw.cmd` (generated by Initializr) download the Maven version recorded in `.mvn/wrapper`, so every developer and CI job builds with the same Maven without a global install. Handy flags: `-o` (offline), `-q` (quiet), `-U` (force update of snapshots), `-pl module -am` (build one module and what it needs), `-T 1C` (one thread per core).

### 🟡 Maven versus Gradle

| | Maven | Gradle |
|---|---|---|
| Build file | Declarative XML (`pom.xml`) | Groovy or Kotlin script (`build.gradle`) |
| Model | Fixed lifecycle, plugins bind to phases | Task graph; you define and wire tasks |
| Incremental / cached builds | Limited by default | Strong: up-to-date checks and build cache |
| Learning curve | Low, very uniform | Higher, more flexible |
| In Spring Boot | Default in Initializr | Fully supported alternative |

:::danger[Interview Trap: `mvn package` does not clean]
`package` only adds to `target/`. If you deleted or renamed a class, its old `.class` file can still be in `target/classes` and end up in the JAR. Use `mvn clean package` whenever you need to be sure the output reflects the current sources.
:::

## 💻 Maven Implementation

:::tip[Run it yourself]
The Maven snippets below come from your notes and the standard plugin documentation; they could not be executed in the environment used to write this page (it cannot reach Maven Central). Run each command in your `learningspringboot` project and compare with the logs in your notes. Check the plugin versions against the Boot BOM of your Boot version, which manages most of them.
:::

### 1. The Boot POM skeleton

```xml title="pom.xml (the blocks explained in chapter 3)" showLineNumbers
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>

    <parent>                                          <!-- inherited config + BOM of versions -->
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-parent</artifactId>
        <version>3.2.3</version>
        <relativePath/>
    </parent>

    <groupId>com.conceptandcoding</groupId>           <!-- coordinates (GAV) -->
    <artifactId>learningspringboot</artifactId>
    <version>0.0.1-SNAPSHOT</version>

    <properties>
        <java.version>17</java.version>               <!-- reference anywhere as ${java.version} -->
    </properties>

    <dependencies>
        <dependency>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-web</artifactId>   <!-- no version: managed by the parent -->
        </dependency>
        <dependency>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-test</artifactId>
            <scope>test</scope>                                <!-- test classpath only, never packaged -->
        </dependency>
    </dependencies>

    <build>
        <plugins>
            <plugin>
                <groupId>org.springframework.boot</groupId>
                <artifactId>spring-boot-maven-plugin</artifactId>   <!-- repackage into the fat JAR -->
            </plugin>
        </plugins>
    </build>
</project>
```

### 2. Binding an extra goal to `validate`

```xml title="Checkstyle bound to the validate phase (from your notes)" showLineNumbers
<plugin>
    <groupId>org.apache.maven.plugins</groupId>
    <artifactId>maven-checkstyle-plugin</artifactId>
    <version>3.1.2</version>
    <executions>
        <execution>
            <id>validate-checkstyle</id>
            <!-- highlight-next-line -->
            <phase>validate</phase>               <!-- which slot of the lifecycle -->
            <goals>
                <goal>check</goal>                <!-- which plugin goal to run there -->
            </goals>
        </execution>
    </executions>
    <configuration>
        <configLocation>myCodeStyle.xml</configLocation>
    </configuration>
</plugin>
```

### 3. Binding PMD to `verify`

```xml title="PMD static analysis bound to the verify phase (from your notes)" showLineNumbers
<plugin>
    <groupId>org.apache.maven.plugins</groupId>
    <artifactId>maven-pmd-plugin</artifactId>
    <version>3.21.2</version>
    <executions>
        <execution>
            <id>pmd-analysis</id>
            <!-- highlight-next-line -->
            <phase>verify</phase>
            <goals>
                <goal>pmd</goal>
            </goals>
        </execution>
    </executions>
</plugin>
```

### 4. The commands and what each one runs

| Command | Phases run (in order) | Where to look afterwards |
|---|---|---|
| `mvn validate` | validate | nothing new |
| `mvn compile` | validate, compile | `target/classes` |
| `mvn test` | + test | `target/surefire-reports` |
| `mvn package` | + package | `target/learningspringboot-0.0.1-SNAPSHOT.jar` and `.jar.original` |
| `mvn verify` | + verify | PMD / integration-test results |
| `mvn install` | + install | `~/.m2/repository/com/conceptandcoding/learningspringboot/0.0.1-SNAPSHOT/` |
| `mvn deploy` | + deploy | the remote repository (needs `distributionManagement`) |
| `mvn clean package` | clean lifecycle, then up to package | fresh `target/` |

### 5. The local repository location in `settings.xml`

```xml title="~/.m2/settings.xml" showLineNumbers
<settings xmlns="http://maven.apache.org/SETTINGS/1.0.0"
          xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
          xsi:schemaLocation="http://maven.apache.org/SETTINGS/1.0.0 http://maven.apache.org/xsd/settings-1.0.0.xsd">

    <!-- Local repository: where Maven stores downloaded and installed artifacts -->
    <localRepository>${user.home}/.m2/repository</localRepository>

    <!-- some other configuration goes here -->
</settings>
```

### 6. A remote repository: POM destination plus credentials

```xml title="pom.xml (destination)" showLineNumbers
<distributionManagement>
    <repository>
        <!-- highlight-next-line -->
        <id>remote-repository-id</id>                 <!-- must match the server id in settings.xml -->
        <url>https://remote-repository-url</url>
    </repository>
</distributionManagement>
```

```xml title="settings.xml (credentials, never committed)" showLineNumbers
<settings>
    <servers>
        <server>
            <!-- highlight-next-line -->
            <id>remote-repository-id</id>             <!-- same id as in the POM -->
            <username>remote-repository-username</username>
            <password>remote-repository-password</password>
        </server>
    </servers>
</settings>
```

### 7. Everyday command line

```bash title="Commands you will actually use"
mvn clean package                     # fresh build up to the JAR
mvn clean install -DskipTests         # build and install, skipping test execution
mvn help:effective-pom                # see the merged POM Maven really uses
mvn dependency:tree                   # resolved dependency tree (find version clashes)
mvn spring-boot:run                   # run the app straight from Maven (Boot plugin goal)
java -jar target/learningspringboot-0.0.1-SNAPSHOT.jar   # run the fat JAR
```

## 🧪 Predict the Output

<Predict n="1" title="Which phases run?" output="validate, compile, test, package">

```bash
mvn package
# Which lifecycle phases execute, and in what order?
```

Running a phase executes every earlier phase first and then that phase. `package` therefore runs validate, compile and test before building the JAR; `verify`, `install` and `deploy` do not run. If a test failed, `package` would never be reached.

</Predict>

<Predict n="2" title="Calling a goal directly" output="only compiler compile runs; resources are not copied and no tests run">

```bash
mvn compiler:compile
# fresh project, nothing built before
```

Naming a plugin goal runs just that goal and **no lifecycle phases**. Classes get compiled into `target/classes`, but `process-resources` never ran, so `application.properties` is missing from `target/classes`, and nothing else happened. Compare with `mvn compile`, which copies resources first.

</Predict>

<Predict n="3" title="Deploy with no repository configured" output="build fails at the deploy goal, but install already succeeded">

```bash
mvn deploy
# pom.xml has no distributionManagement element
```

Phases run in order: validate through install complete, so the JAR is already in `~/.m2/repository`. The final deploy goal then fails because the repository element was not specified in the POM inside `distributionManagement`, and the build ends with BUILD FAILURE. Nothing was uploaded, but the local install is not rolled back.

</Predict>

<Predict n="4" title="Skipping tests" output="the test phase still runs, but Surefire reports that tests are skipped; test classes are still compiled">

```bash
mvn package -DskipTests
```

`-DskipTests` does not remove the phase; it tells Surefire to skip executing tests. The test sources are still **compiled**, which is the difference from `-Dmaven.test.skip=true`, where test compilation is skipped as well. The JAR is built either way.

</Predict>

<Predict n="5" title="A test that never runs" output="Tests run: 0 and BUILD SUCCESS">

```java
// src/test/java/com/acme/UserServiceSpec.java
class UserServiceSpec {
    @Test void createsUser() { fail("this would fail"); }
}
// run: mvn test
```

Surefire only picks classes matching its naming conventions (`*Test`, `Test*`, `*Tests`, `*TestCase`). `UserServiceSpec` matches none, so zero tests run and the build is green. Rename it to `UserServiceTest` and the failure appears. A green build with `Tests run: 0` is a classic false sense of safety.

</Predict>

<Predict n="6" title="Package after deleting a class" output="the deleted class can still be inside the JAR">

```bash
# Day 1: mvn package            (contains OldHelper.class)
# Day 2: delete OldHelper.java, then run: mvn package
```

`package` never cleans. `target/classes/OldHelper.class` from the first build is still there, so it is packaged again. Use `mvn clean package` to be sure the artifact reflects the current sources.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From pom.xml to the remote repository">
<Rung q="What is Maven and what problem does it solve?">

A project and dependency management tool configured by a declarative POM. It standardises the layout, resolves and downloads dependencies by coordinates, and runs a fixed build lifecycle through plugins, replacing hand-written Ant scripts and manually managed JARs.

</Rung>
<Rung q="Explain the Maven lifecycle and what mvn package does.">

Phases validate, compile, test, package, verify, install, deploy run in order; running one runs all earlier phases. `mvn package` validates, compiles, runs unit tests and then builds the JAR or WAR through the jar plugin. A failing test or compile error stops it before packaging.

</Rung>
<Rung q="What is the difference between a phase and a goal? How do you add your own step to the build?">

A phase is a named slot in a lifecycle; a goal is a single plugin action and does the actual work. Each phase runs the goals bound to it. You add a step by declaring a plugin in `<build><plugins>` with an `<execution>` that names the `<phase>` and the `<goal>`, as with Checkstyle on `validate` or PMD on `verify`.

</Rung>
<Rung q="What is the difference between install and deploy, and how do credentials get to Maven?">

`install` copies the artifact to the local repository (`~/.m2/repository`); `deploy` uploads it to a remote repository. The remote URL goes in the POM's `distributionManagement`; the username and password go in the user's `settings.xml` under a `<server>` whose `<id>` matches the repository id, so secrets are never committed.

</Rung>
<Rung q="A build works on your machine but a teammate gets a different dependency version and a NoSuchMethodError. How do you investigate?">

Run `mvn dependency:tree` (with `-Dverbose` if needed) to see which version won mediation, remember Maven picks the nearest declaration in the tree, check `mvn help:effective-pom` for managed versions, and fix it by declaring the version explicitly or in `dependencyManagement`, or by excluding the unwanted transitive dependency. In Boot, prefer the BOM-managed version instead of overriding it casually.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[CI is green but the broken test never ran]
**Symptom:** a bug reaches production although CI reported BUILD SUCCESS, and the failing scenario had a test.
**Why:** the log shows `Tests run: 0`. The class was named `OrderServiceSpec`, which Surefire's default naming convention does not match, so it was never executed. (A second common cause is the build running with `-DskipTests` or `-Dmaven.test.skip=true`.)
**Fix:** rename the class to `*Test` / `*Tests`, or configure Surefire `includes`. Re-run and watch the failure appear.
**Prevention:** make CI fail when no tests ran for a module, never use skip flags in the pipeline, and read the `Tests run:` line in the log of any new test class.
:::

:::incident[mvn deploy fails after the build succeeded]
**Symptom:** the pipeline runs for minutes, compiles, tests and installs, then fails at the last step with an error that the repository element was not specified inside `distributionManagement`.
**Why:** the POM has no destination, or the `<id>` in `distributionManagement` does not match any `<server>` entry in the CI machine's `settings.xml`, so Maven has neither a target nor credentials (a mismatch usually shows up as a 401 instead).
**Fix:** add the `distributionManagement` block, and inject `settings.xml` with the matching server id from the CI secret store.
**Prevention:** keep the POM destination in version control and the credentials only in CI secrets; run a dry deploy to a staging repository whenever the pipeline changes.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"Explain the Maven build lifecycle."** Seven phases in order: validate, compile, test, package, verify, install, deploy. Running a phase runs every earlier phase first. Phases are only slots; plugin goals bound to them do the work (compiler:compile, surefire:test, jar:jar, install:install, deploy:deploy). There are two other lifecycles, `clean` and `site`.
:::

- **Phase versus goal.** `mvn compile` runs earlier phases; `mvn compiler:compile` runs only that goal.
- **`package` does not clean.** Use `mvn clean package` to avoid stale classes in the JAR.
- **Test naming.** Surefire runs `*Test`, `Test*`, `*Tests`, `*TestCase`; anything else is silently ignored.
- **Skip flags differ.** `-DskipTests` compiles tests; `-Dmaven.test.skip=true` does not.
- **`.jar.original`.** Left by the Spring Boot repackage; deploy or run the main JAR, not the `.original`.
- **SNAPSHOT versions.** Mutable and re-checked remotely; releases are immutable. Never depend on a SNAPSHOT in a release build.
- **Install is local, deploy is remote.** Deploy needs POM destination plus `settings.xml` credentials with the same id.
- **Deploy to Central is not just a URL.** It needs a Central Portal account, GPG signing and credentials.
- **`mvn deploy` does not deploy a web application.** It publishes an artifact to a repository; running the application is a separate step.
- **Scopes.** `provided` and `test` dependencies are not in the packaged JAR; `runtime` is not on the compile classpath.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Basics**
- 🔴 Maven = declarative build and dependency management driven by `pom.xml` (POM); it looks for `pom.xml` in the current directory.
- 🔴 Versus Ant: Ant is imperative (what and how), Maven is declarative with conventions and built-in dependency management.
- 🔴 Layout: `src/main/java`, `src/main/resources`, `src/test/java`; output in `target/`.
- 🔴 Coordinates = groupId + artifactId + version; `-SNAPSHOT` means in progress.

**POM**
- 🔴 Blocks: parent, coordinates, properties, repositories, dependencies, build plugins.
- 🔴 Dependency scopes: `compile` (default), `provided`, `runtime`, `test`.
- 🟠 The Boot parent supplies a BOM, so starters need no version; no parent means the Super POM.
- 🟠 `mvn help:effective-pom` shows the merged POM; `mvn dependency:tree` shows resolved dependencies.

**Lifecycle**
- 🔴 Phases: validate, compile, test, package, verify, install, deploy. A phase runs all earlier ones.
- 🔴 Phase = slot, goal = work (`plugin:goal`); `mvn compiler:compile` runs one goal and no phases.
- 🔴 `validate` can host Checkstyle, `verify` can host PMD or integration tests, bound with `<build>` and `<execution>`.
- 🔴 `compile` → `target/classes`; `test` → Surefire, build stops on failure; `package` → JAR or WAR, Boot adds `.jar.original`.
- 🟠 Three lifecycles: `clean`, `default`, `site`; `package` does not clean.
- 🟡 `-DskipTests` (compile, don't run) vs `-Dmaven.test.skip=true` (neither).

**Repositories**
- 🔴 `install` → local repository `~/.m2/repository` (`localRepository` in `settings.xml`).
- 🔴 `deploy` → remote repository: `distributionManagement` in the POM plus a `<server>` with the same id and credentials in `settings.xml`.
- 🟠 Without `distributionManagement`, deploy fails after install succeeded.
- 🟡 Maven Central uploads need a Central Portal account and signing; the public URL is read-only for you.

:::speak[Walk me through the Maven build lifecycle]
Maven is a declarative build tool: I describe the project in pom.xml, with coordinates, dependencies and plugins, and Maven supplies the build. The default lifecycle is a fixed sequence of phases: validate, compile, test, package, verify, install and deploy, and running any phase runs every earlier one first. So mvn package validates, compiles the code into target/classes, runs the unit tests with Surefire, and only then builds the JAR; if one test fails, nothing is packaged. The phases themselves are just slots. The work is done by plugin goals bound to them, like compiler compile, surefire test and jar jar, and I can bind my own, for example Checkstyle on validate or PMD on verify. Install copies the artifact into my local repository under dot m2, so other projects on my machine can use it. Deploy uploads it to a remote repository, which needs distributionManagement in the POM and credentials with a matching id in settings.xml. And mvn clean, from a separate lifecycle, deletes target so the next build is fresh.
:::

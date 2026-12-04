---
title: "Introduction, Setup & Layered Architecture"
sidebar_position: 1
---

:::tip[TL;DR (30-Second Interview Pitch)]
A **servlet** is a Java class that turns an HTTP request into a response, and a **servlet container** (Tomcat) creates it, routes requests to it and manages its lifecycle. The **Spring Framework** removes the servlet pain points with **Inversion of Control / Dependency Injection**, annotation-based configuration and **Spring MVC** (`DispatcherServlet`), and **Spring Boot** removes the remaining setup pain with **starters** (dependency management), **auto-configuration** and an **embedded server**, following *convention over configuration*. A Boot project is created at start.spring.io and organised into a **Controller → Service → Repository** layered architecture, with DTOs, entities, utilities and configuration alongside.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** none, this is the first page of the Spring Boot tab.
**This page:** the story from servlets to Spring to Spring Boot (Concept && Coding notes 1 and 2: *Introduction* and *Project Setup*), how to create a project with Spring Initializr, and the layered architecture every later page assumes.
**Next:** [Maven and Its Lifecycle](./02-maven-and-lifecycle.md).
:::

## 🧭 Start Here

Every Java web application, whatever framework it uses, is ultimately a servlet running inside a servlet container. If you only ever write `@RestController` classes you can forget that for years, but it comes back in interviews as "what is `DispatcherServlet`?", "what is Tomcat doing in my Boot app?" and "why does Spring Boot exist when Spring already existed?". This page answers those questions by walking through the history in the order the pain appeared: first the raw servlet model, then what was wrong with it, then how Spring fixed each problem, then what was still annoying about Spring, and finally how Spring Boot removed that too.

Two ideas carry most of the weight. The first is **Inversion of Control**: instead of your classes creating the objects they need, a container creates them and hands them over. That single change is why Spring code is testable and why Spring can add transactions, security and caching around your classes without you asking. The second is **convention over configuration**: Spring Boot picks sensible defaults for everything (port 8080, Tomcat, JSON with Jackson, a `DispatcherServlet` mapped to `/`), and you override only what you disagree with.

The page then turns practical. You will create a project with Spring Initializr, read the generated `pom.xml` and main class, and learn the **layered architecture** (controller, service, repository, plus DTOs and entities) that almost every Spring Boot codebase and every interview question about project structure is based on.

The chapters build up in this order:

1. **Servlets and servlet containers**: what Tomcat actually does with a request.
2. **Why servlets were painful**: the four problems Spring set out to solve.
3. **Spring: IoC and Dependency Injection**: tight coupling versus injected dependencies.
4. **Spring MVC and the DispatcherServlet**: the request flow, and the manual setup that Boot later removed.
5. **What Spring Boot adds**: starters, auto-configuration, embedded server, convention over configuration.
6. **Creating a project with Spring Initializr**: every option on the form and the generated project.
7. **Layered architecture**: controller, service, repository, DTO, entity.

| New concept | One-line meaning |
|---|---|
| **Servlet** | A Java class that receives an HTTP request, processes it and returns a response |
| **Servlet container** | The runtime (Tomcat, Jetty, Undertow) that creates servlets, maps URLs to them and manages their lifecycle |
| **`web.xml`** | The XML deployment descriptor that told the container which servlet handles which URL |
| **IoC (Inversion of Control)** | The framework, not your code, creates objects and controls their lifecycle |
| **DI (Dependency Injection)** | The mechanism of IoC: a class declares what it needs and the container supplies it |
| **Bean** | An object created and managed by the Spring container |
| **`DispatcherServlet`** | Spring MVC's single front-controller servlet that routes every request to the right controller method |
| **Starter** | A curated dependency bundle, such as `spring-boot-starter-web`, with compatible versions |
| **Auto-configuration** | Spring Boot registering the beans a typical app needs, based on what is on the classpath |
| **Embedded server** | Tomcat packaged inside your application, so you run a JAR instead of deploying a WAR |
| **Spring Initializr** | The generator at start.spring.io that creates a ready-to-run project skeleton |
| **Layered architecture** | Splitting code into controller, service and repository layers with one job each |
| **DTO / Entity** | The object shape sent over HTTP versus the object shape stored in the database |

:::analogy[A restaurant building]
The **servlet container** is the restaurant building: it has the doors, the power and the rules, and it decides which station handles which order. Each **servlet** is a station (grill, bar, dessert). **Spring** is a professional kitchen manager who hires and equips the staff for you (IoC), so the chef never has to go shopping for ingredients. **Spring Boot** is a fully furnished restaurant you can walk into and open the same day: building, kitchen, menu template and staff already in place.
:::

## 🔴 1. Servlets and Servlet Containers

Before Spring or Spring Boot, there was the **Servlet API**, the foundation that every Java web framework sits on. A **servlet** is just a Java class (it extends `HttpServlet`) whose job is to accept a client request, process it and write back a response. It knows nothing about networking: it never opens a socket or parses raw HTTP. All of that is the job of the **servlet container**, a runtime such as **Tomcat**, Jetty or Undertow. Your compiled application is deployed *into* the container, the container listens on a port, and for every incoming request it decides which servlet should handle it.

How does the container decide? In the classic model it reads a deployment descriptor called **`web.xml`**. That file lists every servlet class and maps URL patterns to servlet names. A request for `/demoservletone/firstendpoint` matches the pattern registered for `DemoServlet1`, so the container invokes that servlet's `doGet` (or `doPut`, `doPost`, and so on, depending on the HTTP method) and then sends the servlet's response back to the client. From Servlet 3.0 onwards the same mapping can be declared with the `@WebServlet` annotation, but the model is identical: one servlet per group of URLs, and the servlet is responsible for everything that happens under those URLs.

```mermaid
flowchart TB
    C["Client"] -->|"HTTP request"| T["Servlet container (Tomcat)<br/>your application is deployed here"]
    T -->|"1. read web.xml: which servlet owns this URL?"| M["Servlet mapping"]
    M -->|"2. invoke that servlet"| S["Servlet (doGet, doPut, ...)"]
    S -->|"3. response"| T
    T -->|"HTTP response"| C
```

This model has a hidden cost. Because one servlet owns many endpoints, the servlet itself must look at the request path and branch on it, as the code in the implementation section shows (`if (path.equals("/")) ... else if (path.equals("/firstendpoint")) ...`). Every new endpoint adds another branch and another line in `web.xml`.

:::tip[🎯 Interview angle]
**"What is a servlet and what is a servlet container?"** A servlet is a Java class that handles an HTTP request and produces a response. A servlet container such as Tomcat is the runtime that creates servlet instances, maps URLs to them (through `web.xml` or `@WebServlet`), calls their `doGet`/`doPost` methods and manages their lifecycle. Spring MVC and Spring Boot are built on top of this: `DispatcherServlet` is simply one very capable servlet.
:::

## 🔴 2. Why Servlets Were Painful

Servlets work, but building a large application directly on them runs into four recurring problems. Each of them is something the Spring Framework was designed to fix, so it is worth being able to name all four.

| Problem with plain servlets | Why it hurts | How Spring fixes it |
|---|---|---|
| **`web.xml` grows without limit** | Every servlet and every URL mapping is XML. Over time the file becomes huge and hard to read or maintain | Annotation-based configuration (`@Component`, `@Controller`, `@Configuration`) replaces `web.xml` |
| **The container owns object creation** | The container instantiates servlets and controls their lifecycle, so you have little control over how objects and their dependencies are built | **Inversion of Control**: a flexible container manages objects and wires dependencies for you |
| **Unit testing is hard** | If objects are created by the container (or by `new` inside your classes), you cannot easily swap in mocks | **Dependency Injection** makes substituting a mock trivial, so tests are simple |
| **REST APIs are awkward** | Handling different HTTP methods, request parameters and path mappings by hand gives code that is hard to read | **Spring MVC** gives an organised, annotation-driven way to map requests and build RESTful APIs |

Spring also integrates cleanly with the rest of the ecosystem (Hibernate, JPA, JDBC, JUnit, Mockito, caching, messaging, security), which is the other reason it won, and is covered in the next chapter. The single most important feature on that list is **dependency injection**, so it gets its own chapter.

:::tip[🎯 Interview angle]
**"What problems of the servlet approach did Spring solve?"** Four: the ever-growing `web.xml` (replaced by annotations), container-controlled object creation (replaced by IoC), hard unit testing (made easy by DI, because dependencies can be mocked), and clumsy REST handling (replaced by Spring MVC). Add integration with Hibernate, JPA, security and testing frameworks as the fifth benefit.
:::

## 🔴 3. The Spring Framework: IoC and Dependency Injection

The core idea of Spring is **Inversion of Control**. Normally your code is in charge: when class A needs class B, A writes `new B()`. With IoC the control is *inverted*: a **container** creates the objects (called **beans**), keeps them, and gives each class the collaborators it declares. The technique the container uses to hand those collaborators over is **Dependency Injection (DI)**.

To see why that matters, look at the version *without* DI. A `Payment` class that needs to look up the sender creates a `User` object itself. That one line causes **tight coupling**, and it hurts in two concrete ways. First, you cannot unit test `Payment.getSenderDetails()` in isolation, because `Payment` builds its own `User`, so the real `User.getUserDetails()` (with its database call) always runs and you have no seam to put a mock in. Second, you cannot change behaviour later: if the application grows different kinds of users (admin, member) you cannot choose one dynamically, because the concrete class is hard-wired inside `Payment`.

With DI, `Payment` only *declares* that it needs a `User`, and Spring supplies one. Two annotations are enough to express it: **`@Component`** tells Spring that it should create and manage this class as a bean, and **`@Autowired`** tells Spring to resolve the dependency and inject it. Now `Payment` neither knows nor cares how the `User` was built, so a test can inject a stub and a production run can inject the real thing.

```mermaid
flowchart LR
    subgraph Without["Without DI"]
        direction TB
        P1["Payment"] -->|"new User()"| U1["User (hard-wired)"]
    end
    subgraph With["With DI"]
        direction TB
        CT["Spring container"] -->|"creates"| U2["User bean"]
        CT -->|"creates and injects User"| P2["Payment bean"]
    end
```

<RuleCard name="Let the container build your objects" tag="IoC / DI" why="Anything you create with new is invisible to Spring: it gets no injection, no proxies, no transactions." remember="Never new a Spring bean">

Declare the dependency, annotate the class, let Spring wire it. Prefer **constructor injection** (a `final` field set in the constructor): the object is never half-built, the dependency cannot be forgotten, and a unit test can just call `new Payment(stub)`. If you do `new Payment()` yourself, an `@Autowired` field stays `null` and the first call throws a `NullPointerException`.

</RuleCard>

:::analogy[Shopping versus delivery]
Without DI, a chef drives to the market for every ingredient, so the dish is tied to one supplier and cannot be practised without real food. With DI the ingredients are *delivered* to the kitchen. The chef cooks the same recipe whether the delivery is real produce or plastic props for a rehearsal, which is exactly what a unit test is.
:::

DI is also the doorway to everything else Spring offers. Because Spring owns object creation, it can wrap your beans with extra behaviour and plug in other technologies: JUnit and Mockito for testing, Hibernate/JDBC/JPA for data access, asynchronous execution, caching, messaging and security. Developers pick the combination that fits and Spring glues it together.

:::tip[🎯 Interview angle]
**"What is the difference between IoC and DI?"** IoC is the principle: the framework controls object creation and lifecycle instead of your code. DI is the technique that implements it: a class declares its dependencies (constructor, setter or field) and the container injects them. The practical benefits are loose coupling and easy testing, because a dependency can be replaced by a mock without touching the class.
:::

## 🟠 4. Spring MVC and the DispatcherServlet

Spring's web module, **Spring MVC**, replaces the "one servlet with a pile of `if` statements" pattern with a single **front controller** called the **`DispatcherServlet`**. It is itself just a servlet, registered once with the container, and by default it handles every URL. When a request arrives the container hands it to `DispatcherServlet`, which then does the routing that you used to do by hand.

The flow has four steps. First, `DispatcherServlet` asks the **HandlerMapping** which controller method matches the request (for example `@GetMapping("/payment")` inside a class mapped to `/paymentapi`). Second, the IoC container supplies an instance of that controller together with its dependencies. Third, the controller method is invoked. Fourth, whatever it returns is converted into the response and sent back through the container to the client.

```mermaid
flowchart TB
    R["Request"] --> TC["Servlet container (Tomcat)"]
    TC --> DS["DispatcherServlet"]
    DS -->|"1. choose the controller"| HM["HandlerMapping"]
    DS -->|"2. get the controller instance with its dependencies"| IOC["IoC container"]
    DS -->|"3. invoke the controller method"| CTRL["Your controller method"]
    CTRL -->|"4. response"| DS
    DS --> TC
    TC --> RS["Response"]
```

Spring MVC removed `web.xml`, but a plain Spring MVC application still needed a fair amount of **manual setup**, which is the pain Spring Boot later targeted. You declare the Spring MVC and servlet dependencies in `pom.xml` one by one and pick compatible versions yourself. You write an `AppConfig` class with `@Configuration`, `@EnableWebMvc` and `@ComponentScan` to turn on MVC and tell Spring which packages to scan. You write a class extending `AbstractAnnotationConfigDispatcherServletInitializer` that registers `DispatcherServlet` and maps it to `/`. Finally you package the application as a **WAR** and deploy it to a servlet container you installed and configured yourself. All four steps appear in the implementation section.

:::tip[🎯 Interview angle]
**"Explain the Spring MVC request flow."** The container passes the request to `DispatcherServlet`, the front controller. It uses `HandlerMapping` to find the matching controller method, gets the controller bean (with its injected dependencies) from the IoC container, invokes the method, and turns the return value into the HTTP response. One servlet, many controllers.
:::

## 🔴 5. What Spring Boot Adds

Spring Boot is not a replacement for Spring; it is Spring with the setup work removed. It is built on the Spring Framework and targets exactly the leftovers from the previous chapter. It gives you three headline features, plus the philosophy that ties them together.

**1. Dependency management (starters).** In a Spring MVC project you list every dependency and worry about whether the versions work together. In Boot you declare the parent `spring-boot-starter-parent` (which fixes a tested set of compatible versions) and then add **starters**. One starter, `spring-boot-starter-web`, pulls in Spring MVC, an embedded Tomcat, JSON support and the other pieces a web app needs, all at mutually compatible versions. You also usually add `spring-boot-starter-test` with `test` scope.

**2. Auto-configuration.** In plain Spring MVC you configure `DispatcherServlet`, `AppConfig`, `@EnableWebMvc` and `@ComponentScan` yourself. Boot does it for you: a single `@SpringBootApplication` class with a `main` method that calls `SpringApplication.run(...)` is the entire bootstrap. Boot looks at what is on the classpath and registers the beans a typical application of that kind needs.

**3. Embedded server.** A traditional Spring MVC app is built into a **WAR** (your classes, JSPs, configuration and dependencies) and deployed to a Tomcat you installed separately. In Boot the servlet container is **embedded inside the application**. You build one executable JAR and run it; there is no external server to install, configure or deploy to.

**Convention over configuration.** Boot ships defaults for everything, and you override a value only if you disagree. Run a web starter and you get a server on port 8080 without writing a line of configuration; set `server.port` and you have overridden the convention. The overall promise is a quick path to a **production-ready** application that you can run as fast as possible.

| Concern | Plain servlets | Spring MVC | Spring Boot |
|---|---|---|---|
| URL to code mapping | `web.xml` or `@WebServlet`, manual branching | `DispatcherServlet` plus annotations | Same, auto-registered |
| Object creation | Container / `new` | IoC container, DI | Same |
| Dependencies and versions | Manual | Manual, one by one | Starters and a managed BOM |
| Configuration | `web.xml` | `AppConfig`, `@EnableWebMvc`, `@ComponentScan`, initializer class | Auto-configuration |
| Server | Install Tomcat, deploy a WAR | Install Tomcat, deploy a WAR | Embedded, `java -jar` |
| Setup effort | High | Medium | Minimal |

:::analogy[Empty plot versus furnished flat]
Plain Spring MVC is buying an empty plot: you design the plan, order each fitting and check every part is the right size. Spring Boot is a furnished flat: the walls, wiring and plumbing are already compatible, and you only move the things you disagree with. You can still knock a wall down (override a default), but you never start from bare ground.
:::

:::tip[🎯 Interview angle]
**"What is the difference between Spring and Spring Boot?"** Spring is the framework (IoC/DI, MVC, data access, security). Spring Boot sits on top of it and removes setup: starters for dependency management, auto-configuration so you do not hand-wire `DispatcherServlet` or component scanning, an embedded server so you run a JAR rather than deploy a WAR, and sensible defaults under convention over configuration.
:::

## 🔴 6. Creating a Project with Spring Initializr

The standard way to start a Boot project is **Spring Initializr** at **start.spring.io** (IDEs such as IntelliJ and Spring Tools wrap the same service). You fill in a short form, optionally add dependencies, and it generates a zip containing a build file and a runnable skeleton. Each field on the form has a meaning.

| Field | What it means | Value used in these notes |
|---|---|---|
| **Project** | The build tool: Maven or Gradle (Groovy or Kotlin DSL) | Maven |
| **Language** | Java, Kotlin or Groovy | Java |
| **Spring Boot** | The Boot version. `SNAPSHOT` is a nightly development build, `M1`/`RC1` are milestones and release candidates, a plain number is a stable GA release. Pick the latest stable one for real work | 3.2.x (stable) |
| **Group** | Your organisation's reverse-domain id, the Maven `groupId` | `com.conceptandcoding` |
| **Artifact** | The project id, the Maven `artifactId` | `learningspringboot` |
| **Name / Description** | Human-readable project name and description | `springboot application` / `project for learning spring boot` |
| **Package name** | The root Java package, derived from group and artifact | `com.conceptandcoding.learningspringboot` |
| **Packaging** | `Jar` builds an executable JAR with the embedded server (the Boot default). `War` is for deploying to an external servlet container | Jar |
| **Java** | The Java version your code is built for. Spring Boot 3 and later require **Java 17 or newer** <Since v="17" /> | 17 |
| **Dependencies** | Starters to add. **Spring Web** gives you Spring MVC, REST support and an embedded Tomcat | Spring Web |

The generated project has a conventional layout. The build file `pom.xml` sits at the root (with the Maven wrapper scripts `mvnw` and `mvnw.cmd`), your code goes under `src/main/java` in the package you chose, configuration and static files go under `src/main/resources` (starting with an empty `application.properties`), and tests live under `src/test/java`. The main class carries `@SpringBootApplication`, and the `pom.xml` declares the parent, your coordinates, the Java version, the two starters and the `spring-boot-maven-plugin` that builds the runnable JAR.

```text title="Generated project layout"
learningspringboot
├── pom.xml
├── mvnw / mvnw.cmd
└── src
    ├── main
    │   ├── java/com/conceptandcoding/learningspringboot/SpringbootApplication.java
    │   └── resources/application.properties
    └── test
        └── java/com/conceptandcoding/learningspringboot/...Tests.java
```

Running the main class starts the whole application: Boot creates the Spring container, auto-configures Spring MVC, starts the embedded Tomcat on port 8080 and registers your controllers. A controller annotated `@RestController @RequestMapping("/myapi")` with a `@GetMapping("/firstapi")` method returning a `String` answers at `http://localhost:8080/myapi/firstapi`, because the class-level and method-level paths are joined.

:::tip[🎯 Interview angle]
**"How do you create a Spring Boot project, and what does packaging as a JAR versus a WAR mean?"** Use Spring Initializr (start.spring.io or the IDE): choose the build tool, language, a stable Boot version, the group and artifact, the Java version and the starters you need. Packaging as a JAR gives a self-contained executable with an embedded server that you start with `java -jar`; a WAR is only needed when you must deploy into an existing external servlet container.
:::

## 🔴 7. Layered Architecture

Real Spring Boot applications are organised into **layers**, each with one responsibility, so that HTTP concerns, business rules and database access do not tangle together. The three main layers form a straight line from the client to the database.

```mermaid
flowchart TB
    CL["Client"] <--> CO["Controller layer<br/>HTTP in and out"]
    CO <--> SE["Service layer<br/>business logic"]
    SE <--> RE["Repository layer<br/>data access"]
    RE <--> DB[("Database")]
    DTO["DTO"] -.-> CO
    ENT["Entity"] -.-> RE
    UTIL["Utility"] -.-> SE
    CFG["Configuration"] -.-> CO
```

The **controller layer** is the entry point for clients. It maps URLs to methods, reads the request (path variables, query parameters, body), calls the service and shapes the HTTP response. It contains no business logic. The **service layer** holds the business rules and orchestrates the work: it calls one or more repositories, applies the rules and converts between the database shape and the API shape. The **repository layer** is the only code that talks to the database: it runs the queries and returns entities. Calls go downward (controller to service to repository) and results come back upward; a controller should never call a repository directly, and a repository should never know about HTTP.

Alongside the layers sit four kinds of supporting classes, shown on the diagram as the boxes around the main flow. A **DTO (Data Transfer Object)** is the shape that crosses the HTTP boundary (request and response bodies), so you can expose exactly the fields you want. An **Entity** is the shape that maps to a database table. Keeping them separate means a change to the table does not silently change your public API, and sensitive columns are never exposed by accident. **Utility** classes hold shared helpers, and **Configuration** classes hold bean definitions and settings.

Spring gives each layer a **stereotype annotation**, all of which are specialisations of `@Component` and so make the class a managed bean: `@RestController` (or `@Controller`) for the web layer, `@Service` for business logic and `@Repository` for data access. `@Repository` additionally translates persistence exceptions into Spring's exception hierarchy. The code in the implementation section follows one request, `GET /payments/7`, through all three layers and shows the entity being mapped to a response DTO on the way back.

| Layer | Annotation | Responsibility | Must not |
|---|---|---|---|
| Controller | `@RestController` | HTTP mapping, request parsing, response status | Contain business rules or queries |
| Service | `@Service` | Business logic, orchestration, DTO/entity mapping | Know about HTTP or SQL details |
| Repository | `@Repository` | Database access | Contain business rules or HTTP concepts |

:::analogy[Waiter, chef and pantry]
In a restaurant the **waiter** (controller) takes the order and serves the plate but never cooks. The **chef** (service) decides how the dish is made and combines ingredients. The **pantry clerk** (repository) is the only one who goes into the store room. The order slip the customer sees (DTO) is not the same as the stock sheet in the pantry (entity), and that separation lets the pantry reorganise without reprinting the menu.
:::

:::tip[🎯 Interview angle]
**"Explain the layered architecture of a Spring Boot application."** Three layers with one job each: the controller handles HTTP, the service holds business logic, the repository talks to the database. DTOs carry data over the API boundary, entities map to tables, and the service converts between them. Dependencies point one way, down the stack, which keeps each layer independently testable and replaceable.
:::

## ⚙️ Going Deeper (Spring Boot Internals)

### 🔴 What `@SpringBootApplication` really is

It is a meta-annotation that combines three others: `@SpringBootConfiguration` (a specialised `@Configuration`, so the class can declare beans), `@EnableAutoConfiguration` (switches on auto-configuration) and `@ComponentScan` (scans the class's own package and all sub-packages for `@Component`, `@Service`, `@Repository`, `@Controller` and friends). Two consequences follow. Auto-configuration is simply Spring's `@Enable...` mechanism applied at scale, and **component scanning starts at the package of the main class**, so classes outside that package tree are silently not found.

### 🔴 What `SpringApplication.run` does

It creates the application context (the IoC container), applies auto-configuration, scans and registers your beans, and, for a web application, creates and starts the **embedded servlet container** and registers `DispatcherServlet` with it. When `run` returns, the server is already listening, on port 8080 unless `server.port` says otherwise.

### 🔴 How auto-configuration decides

Auto-configuration classes are listed in a file inside the Boot autoconfigure jar (`META-INF/spring/org.springframework.boot.autoconfigure.AutoConfiguration.imports`) and are guarded by **conditions** such as `@ConditionalOnClass` (only if a library is on the classpath) and `@ConditionalOnMissingBean` (only if you have not defined your own). That is why adding `spring-boot-starter-web` is enough to get Spring MVC and Tomcat, and why defining your own bean of the same type quietly replaces the default. Starting the app with `--debug` prints a **conditions report** showing what was applied and why.

### 🟠 The parent POM and the starter

`spring-boot-starter-parent` provides dependency management (a BOM of tested versions, so most dependencies need no `<version>`), the default Java level, UTF-8 encoding and pre-configured plugin settings. `spring-boot-starter-web` is a dependency bundle: Spring MVC, the Tomcat starter, JSON support (Jackson) and the core Boot starter. The `spring-boot-maven-plugin` repackages the build into a **fat (executable) JAR** that contains your classes, all dependencies and a launcher, which is what makes `java -jar app.jar` work. Swapping the embedded server (Jetty or Undertow instead of Tomcat) is a matter of excluding the Tomcat starter and adding the other one.

### 🟠 How Spring MVC registered `DispatcherServlet` without `web.xml`

In the manual setup, your `AbstractAnnotationConfigDispatcherServletInitializer` subclass works because Servlet 3.0 lets a container discover initialisers on the classpath at startup, and Spring supplies one that finds all `WebApplicationInitializer` classes and runs them. The method `getRootConfigClasses` configures the **root context** (shared middle-tier beans such as services and repositories), `getServletConfigClasses` configures the **servlet context** (web beans such as controllers) and `getServletMappings` returns the URL patterns. Spring Boot collapses these into **one** application context, which is simpler and what almost every Boot application uses.

### 🟡 Versions: Boot 3, the Jakarta namespace and Boot 4

<Since v="17" /> Spring Boot 3 (built on Spring Framework 6) requires Java 17 and moved from the `javax.*` packages to **`jakarta.*`** (Jakarta EE 9+), so `javax.servlet` becomes `jakarta.servlet`; Boot 3.2.x pairs with Spring Framework 6.1.x. Spring Boot 4 (built on Spring Framework 7, GA in November 2025) keeps the Java 17 baseline, moves to Jakarta EE 11 and splits the autoconfigure jar into modules; the model on this page (starters, auto-configuration, embedded server, `DispatcherServlet`) is unchanged.

:::danger[Interview Trap: Boot does not replace Spring MVC]
"Spring Boot uses its own web framework" is wrong. A Boot web application **is** a Spring MVC application: `spring-boot-starter-web` brings in Spring MVC and a `DispatcherServlet`, and Boot only auto-configures it. Everything on the MVC request-flow chapter still happens.
:::

## 💻 Java Implementation

Blocks 1, 2, 3 and 7 are plain Java and were compiled and run on JDK 21, with outputs copied from the runs. Blocks 4, 5 and 6 need the Servlet API, Spring and Tomcat on the classpath, so they show your notes' code (with the corrections described in block 4) rather than a run from this workspace; the Hello endpoint in block 6 is the one to run yourself with `mvn spring-boot:run`.

### 1. Tight coupling: `Payment` builds its own `User`

```java title="TightCoupling.java" showLineNumbers
public class TightCoupling {
    static class User {
        String getUserDetails(String id) {
            System.out.println("User.getUserDetails -> real lookup (DB call)");
            return "user-" + id;
        }
    }

    static class Payment {
        // highlight-next-line
        private final User sender = new User();   // Payment decides WHICH User, and builds it itself

        String getSenderDetails(String userID) {
            return sender.getUserDetails(userID);
        }
    }

    public static void main(String[] args) {
        // "Unit test" for Payment: we cannot stop the real User from running.
        System.out.println(new Payment().getSenderDetails("42"));
        // User.getUserDetails -> real lookup (DB call)
        // user-42
    }
}
```

### 2. Dependency injection by hand: swap the dependency in a test

```java title="ManualDI.java" showLineNumbers
public class ManualDI {
    interface UserService {
        String getUserDetails(String id);
    }

    static class DbUserService implements UserService {
        public String getUserDetails(String id) {
            System.out.println("DbUserService -> real lookup (DB call)");
            return "user-" + id;
        }
    }

    static class StubUserService implements UserService {
        public String getUserDetails(String id) { return "stub-" + id; }
    }

    static class Payment {
        // highlight-next-line
        private final UserService sender;            // depends on the abstraction

        // highlight-next-line
        Payment(UserService sender) {                // the dependency is handed in
            this.sender = sender;
        }

        String getSenderDetails(String userID) { return sender.getUserDetails(userID); }
    }

    public static void main(String[] args) {
        System.out.println(new Payment(new DbUserService()).getSenderDetails("42"));   // production wiring
        // DbUserService -> real lookup (DB call)
        // user-42
        System.out.println(new Payment(new StubUserService()).getSenderDetails("42")); // test wiring
        // stub-42   (no database touched)
    }
}
```

### 3. A 40-line IoC container: what `@Component` and `@Autowired` do

This is a toy, but it is the same two-step idea Spring uses: create one instance per managed class, then fill the injection points.

```java title="MiniContainer.java" showLineNumbers
import java.lang.annotation.*;
import java.lang.reflect.Field;
import java.util.*;

public class MiniContainer {
    @Retention(RetentionPolicy.RUNTIME) @interface Component {}
    @Retention(RetentionPolicy.RUNTIME) @interface Autowired {}

    @Component static class User {
        String getUserDetails(String id) { return "user-" + id; }
    }

    @Component static class Payment {
        @Autowired User sender;                       // no 'new User()' anywhere
        String getSenderDetails(String id) { return sender.getUserDetails(id); }
    }

    @Component static class Report {
        @Autowired User sender;
    }

    static class NotManaged {                         // no @Component: the container ignores it
        @Autowired User sender;
    }

    // The whole "IoC container": instantiate each @Component once, then inject @Autowired fields.
    static Map<Class<?>, Object> start(List<Class<?>> scanned) throws Exception {
        Map<Class<?>, Object> beans = new LinkedHashMap<>();
        for (Class<?> c : scanned) {                  // step 1: instantiate
            // highlight-next-line
            if (c.isAnnotationPresent(Component.class)) {
                beans.put(c, c.getDeclaredConstructor().newInstance());
            }
        }
        for (Object bean : beans.values()) {          // step 2: inject
            for (Field f : bean.getClass().getDeclaredFields()) {
                if (f.isAnnotationPresent(Autowired.class)) {
                    f.setAccessible(true);
                    // highlight-next-line
                    f.set(bean, beans.get(f.getType()));
                }
            }
        }
        return beans;
    }

    public static void main(String[] args) throws Exception {
        Map<Class<?>, Object> ctx = start(List.of(User.class, Payment.class, Report.class, NotManaged.class));

        Payment payment = (Payment) ctx.get(Payment.class);
        Report report = (Report) ctx.get(Report.class);
        System.out.println(payment.getSenderDetails("42"));                        // user-42
        System.out.println("same User bean? " + (payment.sender == report.sender)); // same User bean? true
        System.out.println("managed beans: " + ctx.size());                         // managed beans: 3
        System.out.println("NotManaged in context? " + ctx.containsKey(NotManaged.class)); // NotManaged in context? false

        Payment byHand = new Payment();               // created by hand, the container never saw it
        try {
            byHand.getSenderDetails("42");
        } catch (NullPointerException e) {
            // error-next-line
            System.out.println("by hand -> NullPointerException");                 // by hand -> NullPointerException
        }
    }
}
```

### 4. The servlet way, and the plain Spring MVC setup

The notes' servlet classes, plus the `web.xml` that maps them (or `@WebServlet` as the annotation alternative):

```java title="DemoServlet1.java" showLineNumbers
@WebServlet("/demoservletone/*")
public class DemoServlet1 extends HttpServlet {

    @Override
    protected void doGet(HttpServletRequest request, HttpServletResponse response) {
        String requestPathInfo = request.getPathInfo();

        // highlight-start
        if (requestPathInfo.equals("/")) {
            // do something
        } else if (requestPathInfo.equals("/firstendpoint")) {
            // do something
        } else if (requestPathInfo.equals("/secondendpoint")) {
            // do something
        }
        // highlight-end   (one servlet = manual branching on the path)
    }

    @Override
    protected void doPut(HttpServletRequest request, HttpServletResponse response) {
        // do something
    }
}
```

```xml title="web.xml (one servlet shown; every servlet and URL needs entries like these)" showLineNumbers
<servlet>
    <servlet-name>DemoServlet1</servlet-name>
    <servlet-class>DemoServlet1</servlet-class>
</servlet>

<servlet-mapping>
    <servlet-name>DemoServlet1</servlet-name>
    <url-pattern>/demoservletone</url-pattern>
    <url-pattern>/demoservletone/firstendpoint</url-pattern>
    <url-pattern>/demoservletone/secondendpoint</url-pattern>
</servlet-mapping>
```

The same application with plain Spring MVC (no Boot). The dependency list needs the Servlet API as **`provided`**, because Tomcat supplies it at runtime. The notes list `javax.servlet:servlet-api:2.5` next to Spring 6.1.4, which does not work: Spring 6 is built on Jakarta EE, so the dependency must be `jakarta.servlet-api` 6.0.0.

```xml title="pom.xml (dependencies only, corrected)" showLineNumbers
<dependencies>
    <dependency>
        <groupId>org.springframework</groupId>
        <artifactId>spring-webmvc</artifactId>
        <version>6.1.4</version>
    </dependency>
    <dependency>
        <!-- error-next-line -->
        <!-- ❌ javax.servlet:servlet-api:2.5 (pre-Jakarta, incompatible with Spring 6) -->
        <groupId>jakarta.servlet</groupId>
        <artifactId>jakarta.servlet-api</artifactId>
        <version>6.0.0</version>
        <scope>provided</scope>   <!-- ✅ the container provides it at runtime -->
    </dependency>
</dependencies>
```

```java title="AppConfig.java" showLineNumbers
@Configuration
@EnableWebMvc                                          // turn on Spring MVC
@ComponentScan(basePackages = "com.conceptandcoding")  // where to look for @Controller, @Service ...
public class AppConfig {
    // add configuration here if required
}
```

```java title="MyApplicationInitializer.java" showLineNumbers
public class MyApplicationInitializer extends AbstractAnnotationConfigDispatcherServletInitializer {

    @Override
    protected Class<?>[] getRootConfigClasses() { return null; }                      // no separate root context

    @Override
    protected Class<?>[] getServletConfigClasses() { return new Class[]{AppConfig.class}; }

    @Override
    // highlight-next-line
    protected String[] getServletMappings() { return new String[]{"/"}; }             // DispatcherServlet handles everything
}
```

```java title="PaymentController.java (Spring MVC)" showLineNumbers
@Controller
@RequestMapping("/paymentapi")
public class PaymentController {

    @Autowired
    PaymentService paymentService;

    @GetMapping("/payment")
    // highlight-next-line
    @ResponseBody                         // plain @Controller needs this to return a String body
    public String getPaymentDetails() {
        return paymentService.getDetails();
    }
}
```

Then build a WAR and deploy it into a Tomcat you installed yourself. All of this disappears in the next block.

### 5. Spring Boot: the generated `pom.xml`

```xml title="pom.xml (Spring Boot)" showLineNumbers
<parent>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-parent</artifactId>
    <version>3.2.3</version>
    <relativePath/> <!-- lookup parent from repository -->
</parent>
<groupId>com.conceptandcoding</groupId>
<artifactId>learningspringboot</artifactId>
<version>0.0.1-SNAPSHOT</version>
<name>springboot application</name>
<description>project for learning springboot</description>
<properties>
    <java.version>17</java.version>
</properties>

<dependencies>
    <dependency>
        <groupId>org.springframework.boot</groupId>
        <!-- highlight-next-line -->
        <artifactId>spring-boot-starter-web</artifactId>   <!-- MVC + Tomcat + JSON, versions managed -->
    </dependency>
    <dependency>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-test</artifactId>
        <scope>test</scope>
    </dependency>
</dependencies>

<build>
    <plugins>
        <plugin>
            <groupId>org.springframework.boot</groupId>
            <!-- highlight-next-line -->
            <artifactId>spring-boot-maven-plugin</artifactId>   <!-- builds the executable fat JAR -->
        </plugin>
    </plugins>
</build>
```

### 6. Spring Boot: the whole bootstrap, and the first endpoint

```java title="SpringbootApplication.java" showLineNumbers
@SpringBootApplication
public class SpringbootApplication {

    public static void main(String[] args) {
        // highlight-next-line
        SpringApplication.run(SpringbootApplication.class, args);   // container + auto-config + embedded Tomcat
    }
}
```

```java title="MyController.java" showLineNumbers
@RestController                     // = @Controller + @ResponseBody
@RequestMapping("/myapi")
public class MyController {

    @GetMapping("/firstapi")
    public String getData() {
        return "Hello from concept and coding";
    }
}
```

Run it and open `http://localhost:8080/myapi/firstapi` (class path `/myapi` plus method path `/firstapi`); the browser shows `Hello from concept and coding`.

### 7. A request through the layers

The Spring version uses constructor injection (a class with a single constructor needs no `@Autowired` since Spring 4.3):

```java title="Layers (Spring version)" showLineNumbers
@RestController
@RequestMapping("/payments")
public class PaymentController {
    private final PaymentService paymentService;

    public PaymentController(PaymentService paymentService) {      // injected by Spring
        this.paymentService = paymentService;
    }

    @GetMapping("/{id}")
    public ResponseEntity<PaymentResponse> getPaymentById(@PathVariable Long id) {
        return ResponseEntity.ok(paymentService.getPaymentById(id));
    }
}

@Service
public class PaymentService {
    private final PaymentRepository repo;
    public PaymentService(PaymentRepository repo) { this.repo = repo; }

    public PaymentResponse getPaymentById(Long id) {
        PaymentEntity e = repo.findById(id);
        // highlight-next-line
        return new PaymentResponse(e.id(), e.currency(), e.amount());   // Entity -> DTO
    }
}

@Repository
public class PaymentRepository {
    public PaymentEntity findById(Long id) { /* query the database */ return null; }
}

public record PaymentResponse(long id, String currency, double amount) {}   // DTO
public record PaymentEntity(long id, String currency, double amount) {}     // Entity (becomes a JPA @Entity later)
```

The same three classes with the wiring done by hand and the annotations removed, so the call order can be run and traced:

```java title="Layers.java (plain Java trace)" showLineNumbers
public class Layers {
    record PaymentResponse(long id, String currency, double amount) {}
    record PaymentEntity(long id, String currency, double amount) {}

    static class PaymentRepository {
        PaymentEntity findById(long id) {
            System.out.println("  repository: SELECT ... WHERE id = " + id);
            return new PaymentEntity(id, "INR", 100.50);
        }
    }

    static class PaymentService {
        private final PaymentRepository repo;
        PaymentService(PaymentRepository repo) { this.repo = repo; }

        PaymentResponse getPaymentById(long id) {
            System.out.println("  service: load and map");
            PaymentEntity e = repo.findById(id);
            return new PaymentResponse(e.id(), e.currency(), e.amount());
        }
    }

    static class PaymentController {
        private final PaymentService service;
        PaymentController(PaymentService service) { this.service = service; }

        PaymentResponse getPayment(long id) {
            System.out.println("  controller: GET /payments/" + id);
            return service.getPaymentById(id);
        }
    }

    public static void main(String[] args) {
        PaymentController c = new PaymentController(new PaymentService(new PaymentRepository()));
        System.out.println(c.getPayment(7));
        //   controller: GET /payments/7
        //   service: load and map
        //   repository: SELECT ... WHERE id = 7
        // PaymentResponse[id=7, currency=INR, amount=100.5]
    }
}
```

## 🧪 Predict the Output

<Predict n="1" title="Payment builds its own User" output="User.getUserDetails -> real lookup (DB call), then user-42">

```java
static class Payment {
    private final User sender = new User();
    String getSenderDetails(String userID) { return sender.getUserDetails(userID); }
}
// User.getUserDetails prints "User.getUserDetails -> real lookup (DB call)" and returns "user-" + id
System.out.println(new Payment().getSenderDetails("42"));
```

The real `User` runs, including its database-call print, because `Payment` constructs it itself. There is no seam to substitute a fake, which is exactly the tight coupling that makes `Payment` hard to unit test.

</Predict>

<Predict n="2" title="Same Payment, stubbed dependency" output="stub-42 and no database line">

```java
// Payment now takes a UserService in its constructor
Payment p = new Payment(new StubUserService());   // StubUserService returns "stub-" + id
System.out.println(p.getSenderDetails("42"));
```

Because the dependency is injected through the constructor, the test hands in a stub. `Payment` is unchanged, the database is never touched and the output is `stub-42`. This is the whole payoff of DI for testing.

</Predict>

<Predict n="3" title="Two beans, one dependency" output="same User bean? true">

```java
// MiniContainer: Payment and Report both have an @Autowired User field
Payment payment = (Payment) ctx.get(Payment.class);
Report report = (Report) ctx.get(Report.class);
System.out.println("same User bean? " + (payment.sender == report.sender));
```

The container creates **one** `User` instance and injects that same instance into every class that asks for it, so the reference comparison is `true`. That is Spring's default **singleton** scope (covered on the Bean Scopes page).

</Predict>

<Predict n="4" title="Creating a bean by hand" output="by hand -> NullPointerException">

```java
Payment byHand = new Payment();     // not created by the container
try {
    byHand.getSenderDetails("42");
} catch (NullPointerException e) {
    System.out.println("by hand -> NullPointerException");
}
```

`@Autowired` only means something to the container. An object you create with `new` is never injected, so its `sender` field is still `null` and the call fails. In a real Spring app, the same mistake (`new PaymentService()` inside a controller) is a classic source of a `NullPointerException`.

</Predict>

<Predict n="5" title="A class without @Component" output="managed beans: 3, NotManaged in context? false">

```java
// scanned: User, Payment, Report, NotManaged. Only the first three carry @Component.
Map<Class<?>, Object> ctx = start(List.of(User.class, Payment.class, Report.class, NotManaged.class));
System.out.println("managed beans: " + ctx.size());
System.out.println("NotManaged in context? " + ctx.containsKey(NotManaged.class));
```

The container only manages classes that are marked as components, so `NotManaged` is skipped even though it is scanned. In Spring the same thing happens when you forget `@Service` or `@Component`: there is no bean, and injecting it fails with a "no qualifying bean" error.

</Predict>

<Predict n="6" title="Which URL answers?" output="Hello from concept and coding at http://localhost:8080/myapi/firstapi">

```java
@RestController
@RequestMapping("/myapi")
public class MyController {
    @GetMapping("/firstapi")
    public String getData() { return "Hello from concept and coding"; }
}
// application runs with defaults, no application.properties entries
```

The class-level `@RequestMapping` and the method-level `@GetMapping` are concatenated into `/myapi/firstapi`, and with no configuration the embedded Tomcat listens on the default port 8080. `@RestController` writes the returned `String` straight into the response body.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From servlets to Spring Boot">
<Rung q="What is a servlet, and what does a servlet container do?">

A servlet is a Java class (extending `HttpServlet`) that handles a client request and produces a response. The container (Tomcat) listens for HTTP, uses `web.xml` or `@WebServlet` to pick the servlet for a URL, calls `doGet`/`doPost`, and manages the servlet's lifecycle.

</Rung>
<Rung q="Why did Spring appear when servlets already worked?">

Four reasons: `web.xml` kept growing, the container controlled object creation (hard to customise), unit testing was difficult because dependencies could not be mocked, and REST handling by hand was awkward. Spring answered with annotations, IoC/DI and Spring MVC.

</Rung>
<Rung q="What is the difference between IoC and DI, and why does it help testing?">

IoC is the principle that the framework creates and controls objects; DI is how: dependencies are declared and injected. In a test you can pass a stub or mock to the constructor instead of the real dependency, so the class under test runs in isolation.

</Rung>
<Rung q="What does Spring Boot add on top of Spring MVC?">

Starters and a managed BOM (no version-matching), auto-configuration (no manual `DispatcherServlet`, `@EnableWebMvc` or scan setup), an embedded server (run a JAR, no WAR deployment), and convention-over-configuration defaults. Under the hood it is still Spring MVC.

</Rung>
<Rung q="How does Boot know what to configure, and how would you debug or override it?">

Auto-configuration classes (listed in `AutoConfiguration.imports`) are guarded by conditions like `@ConditionalOnClass` and `@ConditionalOnMissingBean`, so they apply only when a library is present and you have not defined your own bean. Run with `--debug` to print the conditions report, define your own bean to override a default, set properties such as `server.port`, or use `exclude` on `@SpringBootApplication` to switch an auto-configuration off.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Every endpoint returns 404 after "tidying" the packages]
**Symptom:** after moving the main class into `com.acme.app` while controllers stay in `com.acme.api`, the application starts with no errors and no warnings, but every endpoint returns 404.
**Why:** `@SpringBootApplication` includes `@ComponentScan`, which scans only the main class's package and its sub-packages. Classes in `com.acme.api` are outside that tree, so they are never registered as beans and no mapping exists.
**Fix:** move the main class to a package that is a parent of all your code (`com.acme`), or list the packages explicitly with `scanBasePackages`.
**Prevention:** keep the main class at the root package, and add a smoke test (`@SpringBootTest` plus a request to one endpoint) that fails when scanning breaks.
:::

:::incident[After upgrading to Spring Boot 3 the app fails with NoClassDefFoundError on javax.servlet]
**Symptom:** the build succeeds, but startup (or a library) throws `NoClassDefFoundError: javax/servlet/...` or `ClassNotFoundException`.
**Why:** Spring Boot 3 / Spring Framework 6 moved to Jakarta EE, so servlet types live in `jakarta.servlet`. An old dependency (or a copied `javax.servlet-api` entry, like the one in the old setup notes) still references the `javax.*` packages, and Boot 3 no longer provides them.
**Fix:** replace the dependency with its Jakarta-compatible version, change `javax.servlet.*` imports to `jakarta.servlet.*`, and use a migration tool such as OpenRewrite for the bulk rename.
**Prevention:** check library compatibility with the Boot version before upgrading, and read the Boot migration guide.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"What is the difference between Spring and Spring Boot?"** Spring is the core framework (IoC/DI, MVC, data, security). Spring Boot is not a different framework: it sits on top of Spring and removes setup through **starters** (dependency management), **auto-configuration**, an **embedded server** and **convention over configuration**, so you can run a production-ready application with a `main` method and one command.
:::

- **Boot is Spring MVC underneath.** A Boot web app still runs `DispatcherServlet`; Boot only registers and configures it for you.
- **`new` bypasses the container.** An object you create yourself gets no injection, no proxy, no `@Transactional`; its `@Autowired` fields stay `null`.
- **Missing stereotype means missing bean.** Forgetting `@Component`/`@Service`/`@Repository`, or placing the class outside the scanned package tree, gives a "no qualifying bean" error or a silent 404.
- **JAR versus WAR.** Initializr defaults to JAR with embedded Tomcat; choose WAR only for deployment into an external container.
- **Convention is overridable.** The default port 8080 is a convention, not a rule: set `server.port` to change it.
- **`@Controller` versus `@RestController`.** `@RestController` is `@Controller` plus `@ResponseBody`; with a plain `@Controller` a returned `String` is treated as a view name, not as the response body.
- **Layer violations.** A controller calling a repository directly, or a service returning HTTP types, defeats the point of layering and makes testing harder.
- **Entities are not API contracts.** Returning entities directly couples your public API to your table design and can leak sensitive columns, which is why DTOs exist.
- **Java and namespace baselines.** Boot 3+ needs Java 17+ and uses `jakarta.*`, not `javax.*`.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Servlets and containers**
- 🔴 A **servlet** is a Java class that handles a request and returns a response; the **container** (Tomcat) creates it, maps URLs to it (`web.xml` / `@WebServlet`) and manages its lifecycle.
- 🔴 Servlet pains: huge `web.xml`, container-controlled object creation, hard testing, clumsy REST handling.

**Spring: IoC and DI**
- 🔴 **IoC** = the framework creates and controls objects; **DI** = the mechanism that injects declared dependencies.
- 🔴 `@Component` makes a class a managed bean, `@Autowired` asks for injection; prefer **constructor injection**.
- 🔴 `new` bypasses the container: no injection, `NullPointerException` on `@Autowired` fields.
- 🟠 **`DispatcherServlet`** is the front controller: HandlerMapping picks the controller, IoC supplies it, the method runs, the response goes back.
- 🟠 Plain Spring MVC setup needed: dependencies by hand, `AppConfig` (`@EnableWebMvc`, `@ComponentScan`), an initializer class, and a WAR deployed to Tomcat.

**Spring Boot**
- 🔴 Boot adds **starters + parent BOM**, **auto-configuration**, an **embedded server** and **convention over configuration**.
- 🔴 `@SpringBootApplication` = `@SpringBootConfiguration` + `@EnableAutoConfiguration` + `@ComponentScan` (scanning starts at the main class's package).
- 🔴 `SpringApplication.run` creates the context, auto-configures, registers beans and starts the embedded server (port 8080 by default).
- 🟠 Auto-configuration is conditional (`@ConditionalOnClass`, `@ConditionalOnMissingBean`); `--debug` prints the conditions report.
- 🟡 Boot 3+: Java 17 minimum, `jakarta.*` namespace; Boot 4 (Framework 7) keeps Java 17 and moves to Jakarta EE 11.

**Project and architecture**
- 🔴 Spring Initializr fields: build tool, language, Boot version (prefer stable over SNAPSHOT/M1), group, artifact, packaging (Jar or War), Java version, dependencies.
- 🔴 **Layers:** Controller (HTTP) → Service (business logic) → Repository (database); DTO crosses the API, Entity maps the table, utility and configuration support them.
- 🟠 Stereotypes: `@RestController`, `@Service`, `@Repository` are all `@Component` specialisations.

:::speak[What is the difference between Spring and Spring Boot, and how is a Boot project structured?]
Spring is the core framework: inversion of control and dependency injection, Spring MVC, data access and security. It exists because plain servlets had a huge web.xml, let the container own object creation, were hard to unit test and made REST clumsy. Spring Boot is not a different framework; it sits on top of Spring and removes the setup. Starters and a parent BOM manage compatible dependency versions, auto-configuration registers DispatcherServlet and everything else a typical app needs based on the classpath, and an embedded Tomcat means I build a JAR and just run it. Convention over configuration gives me defaults like port 8080, which I override only when needed. I start a project from Spring Initializr and organise it in layers: a controller for HTTP, a service for business logic and a repository for the database, with DTOs for the API and entities for the tables, and dependencies pointing only downward.
:::

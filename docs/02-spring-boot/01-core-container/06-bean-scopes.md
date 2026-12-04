---
title: "Bean Scopes"
sidebar_position: 6
---

:::tip[TL;DR (30-Second Interview Pitch)]
A bean's **scope** says how many instances the container creates and how long each lives. **Singleton** (the default) is one shared instance per container, created eagerly at startup. **Prototype** is a new instance every time it is requested. In a web application there are also **request** (one per HTTP request), **session** (one per HTTP session) and **application** (one per `ServletContext`). The classic trap is injecting a short-lived bean (request, session, prototype) into a long-lived one (a singleton controller): it is wired once, so you need a **scoped proxy** (`proxyMode`) or an **`ObjectProvider`** to get a fresh bean on each use.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Dependency Injection](./05-dependency-injection.md).
**This page:** Bean Scopes (Concept && Coding lecture 7, typed slides and handwritten notes).
**Next:** [Dynamic Bean Initialization](../02-configuration/01-dynamic-beans.md), the first page of the Configuration group.
:::

## 🧭 Start Here

On the Bean page you saw that the container creates beans, and that singleton beans are created at startup while prototype beans are created on demand. That was a preview of a bigger idea: **every bean has a scope**, a rule that answers two questions. *How many instances of this bean exist?* and *How long does each instance live?* The default answer (exactly one, for the whole life of the application) is right for most beans, but a few real situations need something different: an object that must be fresh for each caller, or one that must be private to a single HTTP request or a single user's session.

The page takes the five scopes in the order of the lecture. **Singleton** and **prototype** are the two core scopes that exist in every Spring application. **Request**, **session** and **application** are the web scopes, available only in a web-aware context; each ties the bean's life to something the servlet container manages (a request, a session, the whole web application). After the five scopes comes the part interviewers actually care about: what happens when beans of *different* scopes depend on each other, because a singleton is created once and therefore captures its dependencies once.

The implementation section simulates all five scopes in plain Java (a container with thread-local request state and a session map), so you can see object identities change (or not) exactly as in your notes' hash-code logs, and reproduce the "request scope is not active" failure and its proxy fix.

| New concept | One-line meaning |
|---|---|
| **Scope** | The rule for how many instances of a bean exist and how long each lives |
| **Singleton** | One shared instance per container, created at startup (default) |
| **Prototype** | A new instance every time the bean is requested |
| **Request scope** | One instance per HTTP request |
| **Session scope** | One instance per HTTP session (per user until it expires or is invalidated) |
| **Application scope** | One instance per `ServletContext` (the whole web application) |
| **`@Scope`** | The annotation that sets a bean's scope |
| **Scoped proxy (`proxyMode`)** | A stand-in injected into a longer-lived bean that resolves the right short-lived bean on each call |
| **`ObjectProvider`** | A handle you call to fetch a bean when needed, instead of injecting it once |

:::analogy[Towels in a gym]
A **singleton** is the one big clock on the wall: everyone shares it. A **prototype** is a fresh paper towel: each person takes a new one. A **request**-scoped towel is one you are given for a single workout, a **session**-scoped locker key lasts until you check out, and the **application**-scoped gym rulebook is one copy for the whole building.
:::

## 🔴 1. Singleton Scope (the Default)

**Singleton** is the **default scope**. The container creates **only one instance** of the bean **per IoC container** and returns that same instance to every caller. It is **eagerly initialised**: the object is created at application startup, while the context is being built (the lifecycle and eager/lazy discussion on the Bean page). You can declare it explicitly, but you never need to:

```java
@Scope(ConfigurableBeanFactory.SCOPE_SINGLETON)    // same as @Scope("singleton"), and the default
```

The notes prove it with two controllers that both have an injected `User` bean and print object hash codes. At startup `User initialization` is printed once, and both `TestController1` and `TestController2` show **the same** `User` hash code (`1140202235` in the log). One object, shared everywhere. When you then call `GET /api/fetchUser`, the User is *not* created again.

Two points are easy to get wrong. First, "singleton" in Spring is **not** the Gang-of-Four singleton pattern: the guarantee is *one instance per bean definition per container*, not one per class per JVM. Two differently named beans of the same class are two instances, and two application contexts have two singletons. Second, because one instance is **shared by all threads** (every request is served on a different thread), a singleton bean **must be thread-safe**. The standard way is to keep it **stateless** (no mutable fields that hold request data), which is exactly how services, repositories and controllers are normally written.

| | Singleton |
|---|---|
| Instances | One per container (per bean definition) |
| Created | Eagerly at startup (unless `@Lazy`) |
| Destroyed | When the context closes (`@PreDestroy` runs) |
| Thread-safety | **You** must ensure it (stateless design) |
| Use for | Services, repositories, controllers, configuration |

:::tip[🎯 Interview angle]
**"What is the default bean scope, and is it the same as the Singleton pattern?"** Singleton: one shared instance per Spring container, created eagerly at startup. It is not the GoF singleton: it is one per bean definition per container, not per JVM. Because it is shared by all request threads it must be stateless or thread-safe.
:::

## 🔴 2. Prototype Scope

With **prototype** scope a **new object is created each time** the bean is requested from the container (every injection point, every `getBean`). It is **lazily initialised**: the container does not create it at startup but only when it is actually required. You declare it with:

```java
@Scope(ConfigurableBeanFactory.SCOPE_PROTOTYPE)    // or the string form: @Scope("prototype")
```

The notes' experiment shows the effect. `User` and `Student` are both prototype beans, and `TestController1` is itself prototype scoped. At startup the log shows the beans being created **once** for the controller instance Spring built (`Student instance initialization`, `User initialization`, the hash codes), and when the endpoint is called the log shows a **fresh** set (`TestController1 instance initialization`, `User initialization`, `Student instance initialization`, all with new hash codes). Each request produced new objects because each *lookup* of the prototype produces a new one.

Prototype has a feature that surprises people: **Spring does not manage the full lifecycle of a prototype bean.** The container creates it, injects its dependencies and runs `@PostConstruct`, and then **hands it over and forgets it**. It does **not** call `@PreDestroy` and does not hold a reference, so cleanup is the caller's job. Use prototype for objects that carry per-use state and are cheap to create, such as a command or a builder, not for expensive resources like connections.

| | Prototype |
|---|---|
| Instances | A new one per request to the container |
| Created | Lazily, when requested |
| `@PostConstruct` | Runs on every new instance |
| `@PreDestroy` | **Not called**: the container does not track prototypes |
| Use for | Stateful, short-use objects |

:::tip[🎯 Interview angle]
**"What is prototype scope, and does Spring call @PreDestroy on prototype beans?"** Prototype creates a new instance every time the bean is requested, lazily. Spring creates and wires it but does not manage it afterwards, so destruction callbacks such as `@PreDestroy` are not invoked; the caller must release any resources.
:::

## 🔴 3. Request Scope

**Request scope** creates a **new object for each HTTP request**, and it is lazily initialised: the bean is created the first time something uses it during that request and discarded when the request finishes. It exists only in a **web-aware** application, because it is tied to the request that the servlet container is currently handling. You declare it with `@Scope("request")`, or with the composed annotation `@RequestScope`:

```java
@Component
@Scope("request")
public class User { ... }
```

In the notes' log, the application starts and **no `User` is created**; the first call to `/api/fetchUser` prints `User initialization`, and every further call prints it again with a new hash code. That is one `User` per request, created on demand.

The same `User` is shared *within* a request: if the controller and a service both ask for the request-scoped bean while handling one HTTP call they receive the same instance, and the next request gets another. This makes request scope the natural place for per-request data such as a correlation id, the authenticated tenant or a request-local cache.

:::tip[🎯 Interview angle]
**"What is request scope and when would you use it?"** A new bean instance per HTTP request, created lazily and available only in a web application. It suits per-request state such as a request id, tenant or user context that several beans in the same call chain must share without passing it around.
:::

## 🔴 4. Session Scope

**Session scope** creates a **new object for each HTTP session**, lazily. A session represents one user's visit: the container identifies it with a cookie (`JSESSIONID`) and keeps it **until it expires** (by default after 30 minutes of inactivity, `server.servlet.session.timeout`) or is **invalidated**. The session, and with it the bean, is created when the user first causes it to be needed (the notes put it as "when a user accesses any endpoint, the session is created").

```java
@Component
@Scope(value = "session")          // or @SessionScope
public class User { ... }
```

The notes' four-step experiment shows the whole life cycle. (1) The first call to `/api/fetchUser` prints `User initialization`. (2) A second call in the same browser shows **no** new initialisation and the **same** hash code: the session already holds a `User`. (3) Calling `/api/logout`, which runs `request.getSession().invalidate()`, ends the session. (4) The next `/api/fetchUser` creates a **new** `User`, because the old session and its beans are gone. A different browser would start its own session and get its own bean.

Session beans are the usual home of **per-user state** such as a shopping cart, but they come with operational costs: state lives in server memory, so in a cluster you need sticky sessions or a shared store (Spring Session with Redis), and the bean should be `Serializable` if the session may be replicated. Modern REST APIs avoid sessions (stateless authentication with tokens) for exactly this reason.

:::tip[🎯 Interview angle]
**"What is session scope and what are its drawbacks?"** One bean per HTTP session, created lazily and kept until the session expires or is invalidated; used for per-user state like a cart. Drawbacks: state in server memory, which hampers horizontal scaling (needs sticky sessions or Spring Session), and extra memory per active user.
:::

## 🔴 5. Application Scope

**Application scope** creates **one instance per `ServletContext`**, that is, one for the whole web application, shared by every request and every session. The notes put it as "multiple IoC will run, one object shared across multiple IoC": a web application can have more than one Spring context (a root context and servlet child contexts), and an application-scoped bean is shared across all of them because it is stored as an attribute of the single `ServletContext`.

```java
@Component
@Scope("application")              // or @ApplicationScope
public class AppSettings { ... }
```

In a typical Spring Boot application there is only one context, so application scope behaves almost exactly like singleton. The difference is **where the instance lives**: a singleton belongs to the Spring container, an application-scoped bean to the servlet context. Reach for it only when the object genuinely must be visible to the servlet container itself or to several contexts.

(There is also a **websocket** scope, one bean per WebSocket session; it is rare and follows the same ideas.)

| Scope | Instances | Created | Lives until | Needs web context |
|---|---|---|---|---|
| `singleton` | 1 per container | Startup (eager) | Context closes | No |
| `prototype` | 1 per request to the container | On request (lazy) | Caller drops it (not managed) | No |
| `request` | 1 per HTTP request | First use in the request (lazy) | Request ends | **Yes** |
| `session` | 1 per HTTP session | First use in the session (lazy) | Session expires or is invalidated | **Yes** |
| `application` | 1 per `ServletContext` | First use (lazy) | Web application stops | **Yes** |

:::tip[🎯 Interview angle]
**"List the bean scopes in Spring."** Singleton (default) and prototype everywhere; request, session, application and websocket in a web-aware context. Singleton is eager and shared; prototype is a new object on each request to the container; request, session and application tie the instance to an HTTP request, an HTTP session or the servlet context.
:::

## 🔴 6. Mixing Scopes: the Singleton Trap

Here is the part that causes real bugs. A **singleton is built once**, at startup, and its dependencies are injected **once**, at that moment. If a singleton depends on a bean with a **shorter life** (request, session or prototype), what it receives is a *single* instance (or no instance at all) captured at creation time. Two different failures result.

**Failure 1: a request-scoped bean in a singleton.** The notes try exactly this: `TestController1` is a singleton and has an `@Autowired User user` where `User` is request-scoped. The application **fails to start** with `UnsatisfiedDependencyException: Error creating bean with name 'testController1'`, caused by *Scope 'request' is not active for the current thread; consider defining a scoped proxy for this bean if you intend to refer to it from a singleton.* The reason is the note on the slide: Spring creates a request-scoped bean only when there is an **active HTTP request**, and the singleton is created eagerly during startup, when no request exists, so there is nothing to inject.

The fix is a **scoped proxy**:

```java
@Component
@Scope(value = "request", proxyMode = ScopedProxyMode.TARGET_CLASS)
public class User { ... }
```

With `proxyMode`, Spring injects into the singleton not the real `User` but a **proxy object** (generated with CGLIB for `TARGET_CLASS`, or a JDK proxy for `INTERFACES`). The proxy is created at startup (so the controller starts fine), and **on every method call it looks up the real request-scoped `User` for the current request** and forwards the call. In your log the controller starts first, `User initialization` appears only after `fetchUser api invoked`, and the real bean is created lazily during the request. The composed annotations `@RequestScope` and `@SessionScope` already set `proxyMode = TARGET_CLASS` for you.

**Failure 2: a prototype bean in a singleton.** Nothing crashes, which is worse. The singleton receives **one** prototype instance when it is created and keeps it forever, so "a new object each time" silently becomes "the same object every time". The demo below shows two calls returning the same `User#11`. The fix is to inject a **handle** and ask for a fresh bean when you need it: `ObjectProvider<User>` (call `getObject()`), a `Provider`, or a `@Lookup` method. A scoped proxy with `proxyMode` also works for prototypes, though a provider is clearer.

<RuleCard name="Short-lived into long-lived needs indirection" tag="Scope mixing" why="A singleton injects its dependencies once, so a shorter-lived bean is either unavailable or frozen." remember="Proxy or provider, never a direct reference">

Inject a request, session or prototype bean into a singleton only through a **scoped proxy** (`proxyMode = TARGET_CLASS`, or `@RequestScope`/`@SessionScope`) or an **`ObjectProvider`**. A direct reference either fails at startup (request/session, "scope not active") or silently becomes a single shared instance (prototype).

</RuleCard>

:::analogy[A receptionist and a visitor badge]
A receptionist (the singleton) works all day, but each visitor needs their own badge (a request-scoped bean). If you gave the receptionist one badge at the start of the day, every visitor would share it. A scoped proxy is a receptionist who is given a *badge machine* instead: for every visitor who walks up, the machine issues that visitor's own badge.
:::

:::tip[🎯 Interview angle]
**"What happens if you inject a request-scoped bean into a singleton?"** Without a proxy, startup fails because the singleton is created when no request is active ("Scope 'request' is not active for the current thread"). Declare the bean with `proxyMode = ScopedProxyMode.TARGET_CLASS` (or use `@RequestScope`): a proxy is injected and it resolves the real bean for the current request on each call. For a prototype inside a singleton, inject an `ObjectProvider` instead, or the singleton keeps one instance forever.
:::

## ⚙️ Going Deeper (Scope Internals)

### 🔴 What `@Scope` really sets

`@Scope` places a **scope name** on the `BeanDefinition`; the container delegates creation and lookup to a `Scope` implementation registered under that name. `singleton` and `prototype` are built into the bean factory; `request`, `session` and `application` are registered by the web application context (`WebApplicationContextUtils.registerWebApplicationScopes`) and read the *current* request or session from a thread-bound holder, `RequestContextHolder`. That thread binding explains two behaviours: request-scoped beans fail outside a request thread, and **in an `@Async` method or a thread you create yourself the request is not propagated**, so a request-scoped bean is unavailable there unless you propagate the context.

### 🔴 Singleton and thread safety

All request threads share one singleton instance, so a mutable field (say a `SimpleDateFormat`, a counter or a "current user" field) is a race condition waiting for load. Keep singletons stateless, use immutable or thread-safe types, or move per-request state into a request-scoped bean or method parameters. This is the most common real production bug connected with scopes.

### 🟠 How the scoped proxy works

A scoped proxy is a generated subclass (or interface proxy) whose methods call `beanFactory.getBean(targetName)` on each invocation; the container's scope implementation then returns the instance for the current request or session. Consequences: the proxied class must not be `final` and its methods must not be `final` (CGLIB cannot override them); every call pays a small indirection cost; and `==` or `equals` against the proxy is not the same as against the target.

### 🟠 Lazy singleton versus prototype

`@Lazy` on a singleton delays its creation but it is still **one shared instance** afterwards. Prototype creates a **new instance per lookup**. The Bean page's trap box covers the confusion: lazy is about *when*, scope is about *how many*.

### 🟠 Custom scopes and refresh

You can register your own scope by implementing `org.springframework.beans.factory.config.Scope`. Spring Cloud's `@RefreshScope` is a real-world example: it recreates a bean when configuration changes, which is how some applications change a property without a restart.

### 🟡 Scope and destruction

Singleton beans get `@PreDestroy`/`DisposableBean` callbacks when the context closes. Request and session beans are destroyed (and their destruction callbacks run) when the request or session ends. Prototype beans are never destroyed by the container; if a prototype holds a resource, register cleanup yourself or close it where it is used.

:::danger[Interview Trap: "singleton beans are thread-safe"]
A singleton is **shared**, not **safe**. Spring guarantees there is one instance; it does nothing to protect its mutable state. A controller with a mutable field that stores the current request's user will leak data between concurrent users.
:::

## 💻 Java Implementation

:::tip[Run it yourself]
Blocks 1 to 3 are plain Java, compiled and run on JDK 21: a small simulation of the scopes, with thread-local request state and a session map, so the object identities can be printed (`User#4`, `User#5`, ...). Blocks 4 to 8 are Spring Boot code from your notes; they need Spring on the classpath, which the environment used to write this page could not download, so run them in your project (the notes call `GET /api/fetchUser` on port 8090) and compare with the comments.
:::

### 1. Singleton, prototype, request and session in a mini container

```java title="ScopeDemo.java (core)" showLineNumbers
static int counter = 0;
interface Who { String who(); }
static class User implements Who {
    final int id = ++counter;
    User() { System.out.println("    [ctor] User#" + id); }
    public String who() { return "User#" + id; }
}

static final ThreadLocal<Map<String, Object>> REQUEST = new ThreadLocal<>();        // current request's beans
static final Map<String, Map<String, Object>> SESSIONS = new HashMap<>();            // beans per session id
static final ThreadLocal<String> SESSION_ID = new ThreadLocal<>();
static final Map<String, Object> SINGLETONS = new HashMap<>();

static Map<String, Object> store(String scope) {
    if (scope.equals("request")) {
        // highlight-next-line
        if (REQUEST.get() == null) throw new IllegalStateException(
            "Scope 'request' is not active for the current thread; consider defining a scoped proxy for this bean");
        return REQUEST.get();
    }
    return SESSIONS.computeIfAbsent(SESSION_ID.get(), k -> new HashMap<>());
}
static Who get(String scope) {
    switch (scope) {
        case "singleton": return (Who) SINGLETONS.computeIfAbsent("user", k -> new User());   // one, shared
        case "prototype": return new User();                                                    // new every time
        default:          return (Who) store(scope).computeIfAbsent("user", k -> new User());  // per request / session
    }
}
```

### 2. Scoped proxy: the fix for a request bean inside a singleton

```java title="ScopeDemo.java (proxy)" showLineNumbers
static Who scopedProxy(String scope) {       // like proxyMode = TARGET_CLASS: resolve the real bean on every call
    return (Who) Proxy.newProxyInstance(Who.class.getClassLoader(), new Class<?>[]{Who.class},
            (p, m, a) -> m.invoke(get(scope), a));
}
static class SingletonController {
    final Who held;                          // captured when the controller is created
    SingletonController(Who held) { this.held = held; }
}
```

### 3. The experiments and their output

```java title="ScopeDemo.java (main)" showLineNumbers
System.out.println("  same? " + (get("singleton") == get("singleton")));        // singleton: same? true
System.out.println("  same? " + (get("prototype") == get("prototype")));        // prototype: same? false

request("s1", () -> System.out.println("  request 1: " + get("request").who() + " and " + get("request").who()));
request("s1", () -> System.out.println("  request 2: " + get("request").who()));
// request 1: User#4 and User#4     <- same bean inside one request
// request 2: User#5                <- a new request, a new bean

try { new SingletonController(get("request")); }                                  // no request is active at startup
catch (IllegalStateException e) { System.out.println("  " + e.getMessage()); }
// Scope 'request' is not active for the current thread; consider defining a scoped proxy for this bean

SingletonController ctrl = new SingletonController(scopedProxy("request"));       // proxy: startup is fine
request("s1", () -> System.out.println("  request 3: " + ctrl.held.who()));       // request 3: User#6
request("s1", () -> System.out.println("  request 4: " + ctrl.held.who()));       // request 4: User#7

request("s1", () -> System.out.println("  s1 first : " + get("session").who()));  // s1 first : User#8
request("s1", () -> System.out.println("  s1 again : " + get("session").who()));  // s1 again : User#8
request("s2", () -> System.out.println("  s2       : " + get("session").who()));  // s2       : User#9
SESSIONS.remove("s1");                                                             // like session.invalidate()
request("s1", () -> System.out.println("  s1 after logout: " + get("session").who())); // s1 after logout: User#10

Who injectedOnce = get("prototype");                                               // prototype resolved ONCE inside a singleton
System.out.println("  held bean, call 1: " + injectedOnce.who() + ", call 2: " + injectedOnce.who());
// held bean, call 1: User#11, call 2: User#11     <- "new each time" silently lost
Supplier<Who> provider = () -> get("prototype");                                   // like ObjectProvider.getObject()
System.out.println("  via provider, call 1: " + provider.get().who() + ", call 2: " + provider.get().who());
// via provider, call 1: User#12, call 2: User#13  <- fresh each time again
```

### 4. Singleton scope in Spring (the default)

```java title="TestController1.java (singleton controller)" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class TestController1 {

    @Autowired
    User user;

    public TestController1() {
        System.out.println("TestController1 instance initialization");
    }

    @PostConstruct
    public void init() {
        System.out.println("TestController1 object hashCode: " + this.hashCode()
                + " User object hashCode: " + user.hashCode());
    }

    @GetMapping(path = "/fetchUser")
    public ResponseEntity<String> getUserDetails() {
        System.out.println("fetchUser api invoked");
        return ResponseEntity.status(HttpStatus.OK).body("");
    }
}

@Component
@Scope(ConfigurableBeanFactory.SCOPE_SINGLETON)      // the default, shown explicitly
public class User {
    public User() { System.out.println("User initialization"); }

    @PostConstruct
    public void init() { System.out.println("User object hashCode: " + this.hashCode()); }
}
// startup: User initialization (ONCE); TestController1 and TestController2 print the SAME User hashCode
// each call to /api/fetchUser: only "fetchUser api invoked"
```

### 5. Prototype scope

```java title="User.java and Student.java (prototype)" showLineNumbers
@Component
@Scope(ConfigurableBeanFactory.SCOPE_PROTOTYPE)       // or @Scope("prototype")
public class User {
    public User() { System.out.println("User initialization"); }

    @PostConstruct
    public void init() { System.out.println("User object hashCode: " + this.hashCode()); }
}

@Component
@Scope("prototype")
public class Student {
    @Autowired
    User user;                                         // each Student gets its own User
    public Student() { System.out.println("Student instance initialization"); }

    @PostConstruct
    public void init() {
        System.out.println("Student object hashCode: " + this.hashCode() + " User object hashCode: " + user.hashCode());
    }
}
// every request to the container produces new objects with NEW hash codes; no @PreDestroy is ever called
```

### 6. Request scope and its startup failure

```java title="❌ request-scoped bean in a singleton controller" showLineNumbers
@RestController
@Scope("singleton")
@RequestMapping(value = "/api/")
public class TestController1 {

    @Autowired
    // error-next-line
    User user;                                         // ❌ request scope is not active at startup
    ...
}

@Component
@Scope("request")
public class User { ... }
// UnsatisfiedDependencyException: Error creating bean with name 'testController1' ...
// Scope 'request' is not active for the current thread; consider defining a scoped proxy ...
```

### 7. The scoped-proxy fix

```java title="✅ proxyMode makes the injection work" showLineNumbers
@Component
// success-next-line
@Scope(value = "request", proxyMode = ScopedProxyMode.TARGET_CLASS)
public class User {

    public User() { System.out.println("User initialization"); }

    @PostConstruct
    public void init() { System.out.println("User object hashCode: " + this.hashCode()); }

    public void dummyMethod() { }                      // a method call on the proxy triggers the real bean
}
// startup: TestController1 starts fine (it holds a proxy)
// GET /api/fetchUser -> "fetchUser api invoked", then "User initialization" (created for THIS request)
```

### 8. Session scope with logout

```java title="TestController1.java (session)" showLineNumbers
@RestController
@Scope(value = "session")
@RequestMapping(value = "/api/")
public class TestController1 {

    @Autowired
    User user;

    @GetMapping(path = "/fetchUser")
    public ResponseEntity<String> getUserDetails() {
        System.out.println("fetchUser api invoked");
        return ResponseEntity.status(HttpStatus.OK).body("");
    }

    @GetMapping(path = "/logout")
    public ResponseEntity<String> getUserDetails(HttpServletRequest request) {
        System.out.println("end the session");
        HttpSession session = request.getSession();
        // highlight-next-line
        session.invalidate();                          // the session and its beans are discarded
        return ResponseEntity.status(HttpStatus.OK).body("");
    }
}
// 1. /api/fetchUser  -> User initialization (new session)
// 2. /api/fetchUser  -> same User, no new initialization
// 3. /api/logout     -> end the session
// 4. /api/fetchUser  -> User initialization again (new session, new User)
```

## 🧪 Predict the Output

<Predict n="1" title="Two lookups of a singleton" output="same? true, and the constructor line prints once">

```java
System.out.println(get("singleton") == get("singleton"));
```

Singleton returns the one shared instance, so the references are equal, and the constructor ran only once (at the first, eager creation).

</Predict>

<Predict n="2" title="Two lookups of a prototype" output="same? false, with two constructor lines">

```java
System.out.println(get("prototype") == get("prototype"));
```

Prototype creates a new object for each lookup, so two different `User` objects exist (`User#2` and `User#3` in the run) and the comparison is `false`.

</Predict>

<Predict n="3" title="Request scope inside and across requests" output="request 1: User#4 and User#4, then request 2: User#5">

```java
request("s1", () -> print(get("request").who() + " and " + get("request").who()));
request("s1", () -> print(get("request").who()));
```

Within one request the same request-scoped bean is reused, so both calls give `User#4`. The next request starts with an empty request store, so a new bean (`User#5`) is created.

</Predict>

<Predict n="4" title="Request bean injected into a singleton at startup" output="IllegalStateException: Scope 'request' is not active for the current thread; consider defining a scoped proxy">

```java
new SingletonController(get("request"));   // no request is active while the singleton is created
```

The request store only exists during a request. The singleton is created at startup, so there is nothing to inject and the lookup fails with the exact message Spring uses (wrapped in `UnsatisfiedDependencyException` for the controller bean).

</Predict>

<Predict n="5" title="The same controller with a scoped proxy" output="request 3: User#6 then request 4: User#7">

```java
SingletonController ctrl = new SingletonController(scopedProxy("request"));
request("s1", () -> print(ctrl.held.who()));
request("s1", () -> print(ctrl.held.who()));
```

The proxy is injected once, but each call asks the container for the real request-scoped bean, so the *same controller* sees a different `User` per request. This is `proxyMode = TARGET_CLASS` in action.

</Predict>

<Predict n="6" title="Session lifecycle with an invalidation" output="s1 first: User#8, s1 again: User#8, s2: User#9, s1 after logout: User#10">

```java
request("s1", ...);  request("s1", ...);  request("s2", ...);
SESSIONS.remove("s1");                 // session.invalidate()
request("s1", ...);
```

Requests in session `s1` share one bean; session `s2` has its own. After the session is invalidated, the next request in `s1` creates a new session and therefore a new bean.

</Predict>

<Predict n="7" title="A prototype held by a singleton" output="held bean, call 1: User#11, call 2: User#11 (a provider gives User#12 then User#13)">

```java
Who injectedOnce = get("prototype");        // resolved once when the singleton is created
injectedOnce.who(); injectedOnce.who();     // both calls use the same instance
```

The singleton received a single prototype instance and keeps it, so "new each time" is lost without any error. Fetching through a provider (`ObjectProvider.getObject()`) asks the container each time and returns a fresh bean.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From singleton to scoped proxy">
<Rung q="What bean scopes does Spring have and which is the default?">

Singleton (default), prototype, and in web applications request, session, application and websocket. Singleton is one shared instance per container created at startup; prototype is a new instance per request to the container.

</Rung>
<Rung q="When is each created and destroyed?">

Singleton: eagerly at startup, destroyed when the context closes. Prototype: lazily on each request, never destroyed by the container (no `@PreDestroy`). Request/session/application: lazily on first use within that request, session or servlet context, and destroyed when it ends.

</Rung>
<Rung q="Is a singleton bean thread-safe?">

No. It is one shared instance used by all request threads, so Spring gives no protection. Keep it stateless or make its state thread-safe, and keep per-request data in a request-scoped bean or method parameters.

</Rung>
<Rung q="What happens when you inject a request-scoped bean into a singleton, and how do you fix it?">

Startup fails with "Scope 'request' is not active for the current thread" because the singleton is created with no active request. Use `proxyMode = ScopedProxyMode.TARGET_CLASS` or `@RequestScope`: the singleton holds a proxy that resolves the real bean per request.

</Rung>
<Rung q="And a prototype bean inside a singleton, and what do scoped proxies cost?">

It is injected once and then reused forever, silently defeating the scope. Inject `ObjectProvider<T>` (or use `@Lookup`) and fetch on demand. A scoped proxy is a CGLIB subclass that looks up the target on every call, so the class and methods cannot be `final`, each call has a small indirection cost, and request beans are unavailable in threads where the request is not propagated.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Users see each other's data]
**Symptom:** under load, one user occasionally sees another user's name or cart on their page.
**Why:** a singleton controller (or service) stores the current user in a mutable field. All concurrent requests share that one instance, so the field is overwritten by whichever thread wrote last.
**Fix:** remove the field and pass the user as a method parameter, or move the state into a request-scoped bean injected through a scoped proxy.
**Prevention:** keep singletons stateless, review any non-final field in a controller or service, and add a concurrent test that sends different users in parallel.
:::

:::incident[Application will not start after scoping a bean to the request]
**Symptom:** after adding `@Scope("request")` to a class that a controller injects, startup fails with `UnsatisfiedDependencyException` and "Scope 'request' is not active for the current thread".
**Why:** the controller is a singleton created at startup, when there is no HTTP request, so the request-scoped dependency cannot be resolved.
**Fix:** declare `@Scope(value = "request", proxyMode = ScopedProxyMode.TARGET_CLASS)` (or use `@RequestScope`) so the controller receives a proxy.
**Prevention:** remember that anything injected into a singleton must be a singleton, or reach the singleton through a proxy or provider.
:::

:::incident[Unbounded memory growth from session beans]
**Symptom:** heap usage grows steadily and the service is restarted nightly; a heap dump shows millions of objects held by session-scoped beans.
**Why:** a big object graph (a search-results cache) was attached to a session-scoped bean; sessions live 30 minutes by default and bots create a session per request.
**Fix:** shrink what the session keeps, shorten `server.servlet.session.timeout`, avoid creating sessions for anonymous traffic, or store the data in a shared cache instead.
**Prevention:** prefer stateless APIs, treat session scope as expensive, and monitor active session counts.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"What are the bean scopes and what is the default?"** Singleton is the default (one per container, eager). Prototype is a new instance per request to the container (lazy, no destroy callbacks). Request, session and application are web scopes (one per HTTP request, session and servlet context). Know the singleton trap: a request, session or prototype bean injected into a singleton needs a scoped proxy or an `ObjectProvider`.
:::

- **Spring singleton is not the GoF singleton.** One per bean definition per container.
- **Singleton does not mean thread-safe.** Keep it stateless.
- **Prototype: no `@PreDestroy`.** The container does not track it.
- **Prototype in a singleton is created once.** Use `ObjectProvider` or `@Lookup`.
- **Request/session scope need a web context.** Outside one, or in a thread without the request, they fail.
- **`@RequestScope` and `@SessionScope` already use `proxyMode = TARGET_CLASS`.**
- **Scoped proxies need non-final classes and methods.**
- **`@Lazy` is not a scope.** It delays one shared singleton; prototype makes a new one per lookup.
- **Application scope is per `ServletContext`,** so with a single context it behaves like a singleton.
- **Session beans cost memory** and complicate clustering; prefer stateless designs.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**The scopes**
- 🔴 **Singleton** (default): one instance per container, eager at startup; must be stateless or thread-safe.
- 🔴 **Prototype**: a new instance on each request to the container, lazy; **no `@PreDestroy`**.
- 🔴 **Request**: one per HTTP request, lazy, web only. **Session**: one per HTTP session, lazy, until expiry or `invalidate()`.
- 🟠 **Application**: one per `ServletContext`, shared by all contexts of the web app.
- 🟠 Set with `@Scope("...")` or `ConfigurableBeanFactory.SCOPE_SINGLETON` / `SCOPE_PROTOTYPE`; web composed annotations `@RequestScope`, `@SessionScope`, `@ApplicationScope`.

**Mixing scopes**
- 🔴 A singleton injects dependencies once; a request or session bean in it fails with "Scope 'request' is not active"; fix with `proxyMode = TARGET_CLASS`.
- 🔴 A prototype in a singleton is silently reused; fix with `ObjectProvider` / `@Lookup`.
- 🟠 A scoped proxy resolves the real bean on each call; class and methods must not be `final`.
- 🟡 Request context is thread-bound (`RequestContextHolder`) and is not propagated to `@Async` threads.

:::speak[Explain Spring bean scopes and the problem with mixing them]
A scope decides how many instances of a bean exist and how long they live. Singleton is the default: one shared instance per container, created eagerly at startup, so it has to be stateless because every request thread uses it. Prototype creates a new instance each time the bean is requested; Spring creates and wires it but never destroys it, so no PreDestroy runs. In a web application there are also request scope, one bean per HTTP request, session scope, one per user session until it expires or is invalidated, and application scope, one per servlet context. The trap is mixing scopes. A singleton is created once, at startup, with no request active, so injecting a request-scoped bean directly makes startup fail with scope request is not active for the current thread. The fix is a scoped proxy, proxyMode TARGET_CLASS, or the RequestScope annotation: the singleton holds a proxy that looks up the right request bean on every call. A prototype injected into a singleton fails more quietly, because it is created once and reused forever, so I inject an ObjectProvider and ask for a fresh one when needed.
:::

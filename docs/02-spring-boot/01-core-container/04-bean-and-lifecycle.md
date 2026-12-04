---
title: "Bean and Its Lifecycle"
sidebar_position: 4
---

:::tip[TL;DR (30-Second Interview Pitch)]
A **bean** is a Java object created and managed by the Spring **IoC container** (the `ApplicationContext`). You register beans with **`@Component`** (and its stereotypes), found by **component scanning**, or with **`@Bean`** methods inside a **`@Configuration`** class when you need to supply constructor arguments or configure third-party classes. Singleton beans are created **eagerly at startup**; **prototype** or **`@Lazy`** beans are created on demand. Each bean follows a lifecycle: container starts → **construct** → **inject dependencies** → **`@PostConstruct`** → **use** → **`@PreDestroy`** → destroyed.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Controller-Layer Annotations](./03-annotations.md).
**This page:** Spring Boot beans and their lifecycle (Concept && Coding lecture 5, typed slides and handwritten notes).
**Next:** [Dependency Injection](./05-dependency-injection.md), the next page of this group (constructor, setter and field injection, which this page only introduces).
:::

## 🧭 Start Here

The first page said that Spring is a container that creates your objects and wires them together. This page opens that container and looks inside. The objects it manages are called **beans**, and almost every Spring feature you will meet later (transactions, security, caching, `@Async`) works because the container owns the bean and can wrap or supervise it. So understanding exactly *how a bean is defined, when it is created and what happens to it between birth and death* is the foundation for everything that follows.

The page answers four questions in order. **How do I create a bean?** There are two ways, `@Component` (let Spring instantiate the class) and `@Bean` (you instantiate it in a configuration method), and a failure with `@Component` is the reason `@Bean` exists. **How does Spring find my beans?** Through component scanning and through explicit definitions. **When are they created?** At startup (eager) or on first use (lazy). And **what happens during a bean's life?** Six steps from the container starting to the bean being destroyed, with the hook annotations `@PostConstruct` and `@PreDestroy` that let you run code at two of those steps.

To make the abstract steps visible, the implementation section includes a small plain-Java container that reproduces the lifecycle with real printed output, so you can see the order (constructor first, then injection, then `@PostConstruct`) instead of just memorising it.

| New concept | One-line meaning |
|---|---|
| **Bean** | A Java object that is instantiated, wired and managed by the Spring container |
| **IoC container / `ApplicationContext`** | The component that creates, holds and manages all beans |
| **`@Component`** | Marks a class for Spring to instantiate (convention over configuration) |
| **`@Bean`** | Marks a method whose return value is registered as a bean |
| **`@Configuration`** | Marks a class that contains `@Bean` methods |
| **`@ComponentScan`** | Tells Spring which packages to search for `@Component` classes |
| **Eager initialisation** | The bean is created when the application starts (default for singletons) |
| **Lazy initialisation (`@Lazy`)** | The bean is created only when something first needs it |
| **`@PostConstruct`** | A method that runs once, after construction and dependency injection |
| **`@PreDestroy`** | A method that runs once, just before the bean is destroyed |

:::analogy[A theatre company]
The IoC container is the theatre manager and beans are the actors on its roster. Some actors are called to the building before opening night (eager) and some are only called in when their scene comes up (lazy). Each actor is hired (constructed), handed a costume and props (dependencies injected), does a warm-up (`@PostConstruct`), performs (used), then does a short wrap-up routine (`@PreDestroy`) before leaving when the season ends.
:::

## 🔴 1. What Is a Bean?

In simple terms, a **bean is a Java object that is managed by the Spring container**, also known as the **IoC container**. It is an ordinary object (a POJO); what makes it a bean is not its class but the fact that Spring created it and keeps track of it. The **IoC container** holds all the beans that get created and manages them: it creates them, injects each one's dependencies, controls when they come into existence and when they are destroyed.

Technically the container is an implementation of the `ApplicationContext` interface (the notes call this out in the lifecycle: "`ApplicationContext` provides the implementation of the IoC container"). When Spring Boot starts, `SpringApplication.run(...)` creates an `ApplicationContext`, and everything on this page happens inside it. That `run` call returns the context, which is why you can hold it in a variable and, as chapter 6 shows, close it.

The practical consequence is the rule from the first page: **an object you create with `new` is not a bean**. Spring does not know about it, so it gets no dependency injection, no transactions and no lifecycle callbacks. Only objects the container created are beans, and only beans can be injected into other beans.

:::tip[🎯 Interview angle]
**"What is a Spring bean and what is the IoC container?"** A bean is an object instantiated, assembled and managed by the Spring IoC container; the container (an `ApplicationContext`) creates beans, injects their dependencies and controls their lifecycle. An object created with `new` is not a bean, so it gets none of that.
:::

## 🔴 2. Creating a Bean with `@Component`

The first way to create a bean is to annotate a class with **`@Component`**. This follows the **convention over configuration** approach: instead of describing the bean in a configuration file, you simply mark the class and Spring Boot auto-configures the rest by convention, reducing the need for explicit configuration. The stereotype annotations `@Controller`, `@Service`, `@Repository` and `@RestController` are all specialisations of `@Component`, so each of them also tells Spring to create and manage a bean.

What does Spring actually do with a `@Component` class? It calls the constructor. With a class like

```java
@Component
public class User {
    String username;
    String email;
    // getters and setters
}
```

Spring Boot internally calls `new User()` to create the instance. That works because the class has an implicit no-argument constructor, and Spring needs nothing else to build it. This is the whole reason the notes insist on a default constructor, and it also shows the limit of `@Component`: **Spring can only construct what it can fully figure out by itself.**

Now change the class so its only constructor takes parameters:

```java
@Component
public class User {
    public User(String username, String email) { ... }
}
```

The application **fails to start**. The reason, in the notes' words, is that Spring Boot does not know what to pass in these constructor parameters. More precisely, Spring treats a single constructor as an injection point and tries to find a *bean* for each parameter. There is no bean of type `String` (and you would not want one), so it cannot build the object and stops with an error saying that parameter 0 of the constructor required a bean of type `java.lang.String` that could not be found. Note the nuance: a constructor with parameters is perfectly fine **if** those parameters are themselves beans (a `Payment` constructor taking a `UserService` works, that is constructor injection). The failure is specific to values Spring has no bean for, such as plain strings and numbers.

<RuleCard name="@Component needs a constructor Spring can satisfy" tag="Bean creation" why="Spring builds a @Component class itself, so every constructor parameter must be an existing bean." remember="No bean for a parameter, no startup">

A `@Component` class works with a no-argument constructor or with constructor parameters that are themselves beans. A constructor that needs raw values (`String username`, `int limit`) cannot be satisfied by `@Component`; that is the case for `@Bean` (next chapter), where you call the constructor yourself.

</RuleCard>

:::tip[🎯 Interview angle]
**"How does @Component create a bean, and when does it fail?"** Spring instantiates the class itself by calling its constructor, resolving each constructor parameter as another bean. With a no-arg constructor, or parameters that are beans, it works. If a constructor needs values Spring has no bean for (such as a String), the application fails at startup, and you define the bean yourself with `@Bean`.
:::

## 🔴 3. Creating a Bean with `@Bean` and `@Configuration`

The second way is **`@Bean`**. Here **you** write the code that creates the object and hand the finished object to Spring, which registers it as a bean. This is how you "provide the configuration details" Spring was missing in the failing case. The method lives in a class annotated with **`@Configuration`**:

```java
@Configuration
public class AppConfig {

    @Bean
    public User createUserBean() {
        return new User("defaultusername", "defaultemail");
    }
}
```

The `User` class no longer needs `@Component` at all (it becomes a plain class), and Spring uses the `@Bean` method to build the instance, so the constructor arguments that were unknown are now supplied by you. The **bean name** defaults to the method name (`createUserBean`) and the type is the return type.

`@Bean` solves two problems that `@Component` cannot. First, it supplies **construction values** such as strings, numbers and other configuration. Second, it lets you turn **classes you do not own** into beans: you cannot put `@Component` on a library class like a `DataSource`, an `ObjectMapper` or a `RestTemplate`, but you can return one from a `@Bean` method. Because it is ordinary code, you can also make decisions inside the method (read a property, pick an implementation) before returning the object.

There is one more property that the notes highlight: **if you declare two `@Bean` methods that return the same type, Spring creates two beans of it.** With a second method `createAnotherUserBean` returning `new User("anotherUsername", "anotheremail")`, the container holds two `User` beans (the demo below confirms two objects get created). That is legal, but it creates an ambiguity the moment someone asks for *a* `User`: Spring cannot choose and fails with a `NoUniqueBeanDefinitionException`. You resolve it with `@Primary` (one default), `@Qualifier("beanName")` at the injection point, or by injecting by the bean name; these belong to the Dependency Injection page.

| | `@Component` | `@Bean` |
|---|---|---|
| Put on | A **class** | A **method** in a `@Configuration` class |
| Who calls the constructor | **Spring** | **You** |
| Constructor needs raw values | Not possible | Yes, you pass them |
| Third-party classes | Cannot annotate | Yes |
| Several beans of one type | One per class | As many methods as you write |
| Style | Convention, less code | Explicit, more control |

:::tip[🎯 Interview angle]
**"@Component versus @Bean: when do you use which?"** `@Component` is a class-level annotation that lets Spring instantiate the class by convention. `@Bean` is a method-level annotation inside a `@Configuration` class where I create the object myself, which I need when the constructor requires values Spring cannot supply, when the class is third-party, or when I want several differently configured beans of the same type.
:::

## 🔴 4. How Spring Boot Finds Beans

Defining a bean is half the story; the container must also *discover* the definition. There are exactly two discovery mechanisms, matching the two ways of creating beans.

The first is **`@ComponentScan`**. It scans a specified package and all its sub-packages for classes annotated with `@Component` or any of its stereotypes (`@Service`, `@Repository`, `@Controller`, `@RestController`, `@Configuration`). You rarely write it yourself, because `@SpringBootApplication` already includes `@ComponentScan` and starts scanning at **the package of the main class**. You can override the starting point explicitly:

```java
@SpringBootApplication
@ComponentScan(basePackages = "com.conceptandcoding.learningspringboot")
public class SpringbootApplication {
    public static void main(String[] args) {
        SpringApplication.run(SpringbootApplication.class, args);
    }
}
```

The second mechanism is **explicit definition**: a `@Bean` method inside a `@Configuration` class. The `@Configuration` class itself is found by the scan (it is a `@Component`), after which Spring calls its `@Bean` methods and registers the results. So the practical rule is: a class outside the scanned packages that is not declared through `@Bean` will never become a bean, which is the cause of the "everything returns 404 after moving the main class" incident on the first page and of "no qualifying bean" errors.

:::tip[🎯 Interview angle]
**"How does Spring Boot find the beans in my application?"** Two ways. `@ComponentScan` (included in `@SpringBootApplication`) scans the main class's package and sub-packages for `@Component` and its stereotypes. Explicit definitions through `@Bean` methods in `@Configuration` classes cover everything else. Classes outside the scan that are not declared with `@Bean` are not beans.
:::

## 🔴 5. When Are Beans Created? Eager and Lazy

The second question is timing. Beans are not all born at the same moment, and the difference matters for startup time and for failures.

**Eager initialisation** means the bean is created **when the application starts**. This is the default for beans with **singleton** scope, which is the default scope: the container creates exactly one instance per bean definition, immediately, while the application context is being built. The benefit is that configuration problems (a missing dependency, a failing constructor) are found at startup, not at the first request. In the Spring Boot log from the notes you can see this in the order of the messages: the context finishes initialising and `initializing user` is printed *before* the line saying that Tomcat started on port 8080, because singleton beans are created while the context is being built, before the server starts accepting requests.

**Lazy initialisation** means the bean is created **only when it is actually needed**. Beans whose scope is not singleton, such as **prototype**, are created on demand: each time something asks for one, the container creates a new instance. A singleton can also be made lazy with the **`@Lazy`** annotation:

```java
@Lazy
@Component
public class Order {
    public Order() { System.out.println("initializing Order"); }
}
```

With `@Lazy` the constructor message does not appear at startup. It appears the first time another bean needs an `Order`, or the first time the code asks the context for it. (Strictly, "lazy" and "prototype" are different ideas: `@Lazy` delays creating *one shared* instance, whereas prototype creates a *new* instance per request. Both avoid startup creation.)

| | Eager (default for singleton) | Lazy (`@Lazy`, or non-singleton scope) |
|---|---|---|
| Created | At application startup | On first use |
| Failure discovered | At startup (fail fast) | At first use, possibly in production |
| Startup time | Longer with many beans | Shorter |
| Memory | Allocated upfront | Allocated when needed |
| Typical use | Almost everything | Rarely used, expensive-to-build beans |

Think of lazy as a trade: you gain a faster, lighter start, and you risk discovering a broken bean only when a user triggers it. That is why eager is the safe default for production services, and `@Lazy` is a deliberate optimisation.

:::tip[🎯 Interview angle]
**"When does Spring create beans, and what is @Lazy?"** Singleton beans (the default scope) are created eagerly at startup, so wiring errors fail fast; prototype-scoped beans are created each time they are requested. `@Lazy` defers a singleton until first use, which speeds startup and saves memory but postpones any failure until the bean is first needed.
:::

## 🔴 6. The Bean Lifecycle, Step by Step

Every bean goes through the same sequence, and Spring lets you run your own code at two points in it. The whole flow is:

```mermaid
flowchart TB
    S["1. Application starts"] --> IOC["2. IoC container starts<br/>(configuration loaded via @ComponentScan and @Configuration)"]
    IOC --> C["3. Construct the bean<br/>(constructor runs)"]
    C --> INJ["4. Inject dependencies<br/>(constructor / setter / field)"]
    INJ --> PC["5. @PostConstruct<br/>(your initialisation code)"]
    PC --> USE["6. Bean is ready: use it"]
    USE --> PD["7. @PreDestroy<br/>(your cleanup code)"]
    PD --> D["8. Bean destroyed"]
```

**Step 1: the container starts.** During application startup Spring Boot invokes the IoC container (an `ApplicationContext`). The container uses the configuration and `@ComponentScan` to look out for the classes for which beans need to be created. In the log from your run this is the stretch where you see `Tomcat initialized with port 8080`, then `Initializing Spring embedded WebApplicationContext` and `Root WebApplicationContext: initialization completed`.

**Step 2: construct the bean.** For each bean definition the container calls the constructor. With `@Component public class User { public User() { System.out.println("initializing user"); } }` the line `initializing user` appears in the log once, during startup.

**Step 3: inject the dependencies.** After constructing the bean, Spring injects what it declares. With `@Autowired`, Spring first looks for a bean of the required type. There are three ways to inject: **constructor injection, setter injection and field injection** (the next page covers each and which to prefer). The notes' example gives `User` an `@Autowired Order order` field and makes `Order` `@Lazy`. The log then shows `initializing user` followed by `Lazy: initializing Order`: although `Order` is lazy, creating `User` *needs* an `Order`, so the container creates it at that moment and injects it. This is the correct reading of the note "if the bean is not found, Spring will create one and then inject it": a registered lazy (or prototype) bean is created on demand. If **no bean definition exists at all** for the required type, Spring does **not** invent one; startup fails with an error that no qualifying bean was found (use `@Autowired(required = false)` only for genuinely optional dependencies).

A consequence deserves its own statement, because it is a favourite interview trap: with field injection **the constructor runs before the field is injected**, so inside the constructor `order` is still `null`. Use it only after construction. The next step exists for exactly this.

**Step 4: `@PostConstruct`.** This annotation marks a method that Spring calls **once, after the bean has been constructed and its dependencies injected**, and before the bean is put into use. It is the place to run initialisation that needs the injected collaborators: warm a cache, validate configuration, open a connection. In the notes the method prints `Bean has been constructed and dependencies have been injected`, and in the log it appears right after `initializing user`.

**Step 5: use the bean.** The bean is now a working part of the application: other beans call its methods and it performs business logic. Most of the bean's life is spent here.

**Step 6: `@PreDestroy`.** This annotation marks a method that Spring calls **just before the bean is destroyed**, typically when the application context is closing. It is the place for cleanup: release resources, flush buffers, close connections. To observe it in the notes, the main method keeps the context and closes it:

```java
@SpringBootApplication
public class SpringbootApplication {
    public static void main(String[] args) {
        ConfigurableApplicationContext context = SpringApplication.run(SpringbootApplication.class, args);
        context.close();
    }
}
```

The log then ends with `Bean is about to destroy, in PreDestroyMethod`. In a real service you rarely call `close()` yourself: Spring registers a **JVM shutdown hook**, so a normal stop (SIGTERM, Ctrl+C, `docker stop`) runs the `@PreDestroy` methods too. A `kill -9` skips everything.

Two version notes. In **Spring Boot 3** (Jakarta EE), the annotations come from `jakarta.annotation.PostConstruct` and `jakarta.annotation.PreDestroy`; in Boot 2 they were `javax.annotation.*`, and a wrong import is a compile error after an upgrade. And because Spring creates and wires the bean but does not manage a **prototype** bean after handing it out, **`@PreDestroy` is not called for prototype beans**; the caller owns cleanup.

<RuleCard name="The lifecycle order" tag="Bean lifecycle" why="Initialisation code placed in the wrong step runs before its dependencies exist." remember="Construct, inject, PostConstruct, use, PreDestroy">

1. Constructor runs (injected fields are still `null`). 2. Dependencies are injected. 3. `@PostConstruct` runs (dependencies available). 4. Bean is used. 5. On shutdown, `@PreDestroy` runs. Put code that needs injected collaborators in `@PostConstruct`, never in a field-injected constructor.

</RuleCard>

:::analogy[Starting a shift]
A new cashier is hired (constructed), then handed a till and a scanner (injected), and only after that does the manager say "run the opening checks" (`@PostConstruct`). Asking the cashier to count the till *while still being hired*, before the till has been handed over, is the constructor-null mistake. At closing time the cashier hands back the till and locks up (`@PreDestroy`), but only if the shop is closed properly: a power cut (kill -9) skips the routine.
:::

:::tip[🎯 Interview angle]
**"Explain the Spring bean lifecycle."** The container starts and loads configuration, then for each bean it constructs the object, injects its dependencies, calls the `@PostConstruct` method, and the bean is ready for use. When the context closes, the `@PreDestroy` method runs and the bean is destroyed. The key detail is that dependencies are not available in the constructor with field injection, which is why initialisation logic goes in `@PostConstruct`.
:::

## ⚙️ Going Deeper (Container Internals)

### 🔴 Bean definitions come before beans

The container works in two phases. First it reads the configuration (scanned classes, `@Bean` methods) and builds **`BeanDefinition`** metadata: class, scope, lazy flag, dependencies. Only afterwards does it instantiate beans from those definitions (`refresh()` of the `ApplicationContext`). This separation is why **`BeanFactoryPostProcessor`s** can change definitions before any bean exists, and why a typo in a dependency type is detected at startup, not in the middle of a request.

### 🔴 The full callback order

The three steps you annotate are part of a longer chain. For a singleton bean the order is: instantiate (constructor), populate properties (dependency injection), the `*Aware` callbacks (`BeanNameAware`, `ApplicationContextAware`), `BeanPostProcessor.postProcessBeforeInitialization`, **`@PostConstruct`**, `InitializingBean.afterPropertiesSet()`, a custom `initMethod` (from `@Bean(initMethod = "...")`), `BeanPostProcessor.postProcessAfterInitialization`, then the bean is ready. On shutdown: **`@PreDestroy`**, `DisposableBean.destroy()`, then a custom `destroyMethod`. `@PostConstruct` is itself processed by a `BeanPostProcessor` (`CommonAnnotationBeanPostProcessor`).

### 🟠 Where proxies come from

`postProcessAfterInitialization` is where Spring wraps beans in **proxies** for `@Transactional`, `@Async`, `@Cacheable` and AOP. Because the proxy is created *after* `@PostConstruct`, transactional behaviour is **not** active inside `@PostConstruct`, a classic surprise, and the object you inject into other beans is the proxy, not your original instance.

### 🟠 `@Configuration` is proxied

A `@Configuration` class is subclassed with CGLIB so that calling one `@Bean` method from another returns the **existing singleton** instead of creating a new object each call. If you annotate the class with `@Component` instead (or use `@Configuration(proxyBeanMethods = false)`), those inter-method calls become plain Java calls and each creates a new instance. `proxyBeanMethods = false` is a startup optimisation when no `@Bean` method calls another.

### 🟠 Bean names

A `@Component` bean's name is the decapitalised class name (`user` for `User`, overridable with `@Component("name")`); a `@Bean` bean's name is the method name (overridable with `@Bean("name")`). With two `@Bean` methods of one type, the names are what you use with `@Qualifier` to choose.

### 🟡 Circular dependencies and startup cost

Constructor injection exposes cycles (A needs B, B needs A) as an immediate startup failure, and Spring Boot 2.6+ forbids circular references by default. A large number of eager singletons increases startup time, which is why serverless and native-image applications use lazy initialisation (`spring.main.lazy-initialization=true`) selectively, accepting that wiring errors then appear at first use.

:::danger[Interview Trap: "@Lazy means one bean per request"]
`@Lazy` only delays creating a **singleton** until first use; afterwards every caller still shares that one instance. One new object per request is the **prototype** scope. Mixing the two up (or assuming `@PreDestroy` runs for prototypes) is a common mistake.
:::

## 💻 Java Implementation

:::tip[Run it yourself]
Blocks 1 to 3 are plain Java, compiled and run on JDK 21 with outputs copied from the runs: a tiny container reproduces the bean lifecycle so the *order* of events is visible. Blocks 4 to 8 are Spring Boot code from your notes; they need Spring on the classpath, which the environment used to write this page could not download, so run them in your `learningspringboot` project and compare with the comments (and with the logs in your notes).
:::

### 1. A mini container with the whole lifecycle

It reproduces `@Component` scanning, `@Bean` methods, `@Lazy`, singleton versus prototype, field injection, `@PostConstruct` and `@PreDestroy` (the annotations are our own copies, named like Spring's, so the program needs no libraries):

```java title="MiniBeans.java" showLineNumbers
import java.lang.annotation.*;
import java.lang.reflect.*;
import java.util.*;

public class MiniBeans {
    @Retention(RetentionPolicy.RUNTIME) @interface Component {}
    @Retention(RetentionPolicy.RUNTIME) @interface Bean {}
    @Retention(RetentionPolicy.RUNTIME) @interface Configuration {}
    @Retention(RetentionPolicy.RUNTIME) @interface Lazy {}
    @Retention(RetentionPolicy.RUNTIME) @interface Prototype {}
    @Retention(RetentionPolicy.RUNTIME) @interface Autowired {}
    @Retention(RetentionPolicy.RUNTIME) @interface PostConstruct {}
    @Retention(RetentionPolicy.RUNTIME) @interface PreDestroy {}

    @Component static class Order {
        Order() { System.out.println("  [ctor] Order"); }
    }
    @Lazy @Component static class Invoice {
        Invoice() { System.out.println("  [ctor] Invoice (lazy)"); }
    }
    @Prototype @Component static class Cart {
        Cart() { System.out.println("  [ctor] Cart (prototype)"); }
    }
    @Component static class User {
        @Autowired Order order;
        // highlight-next-line
        User() { System.out.println("  [ctor] User, order injected yet? " + (order != null)); }
        // highlight-next-line
        @PostConstruct void init() { System.out.println("  [@PostConstruct] User, order injected? " + (order != null)); }
        @PreDestroy void bye() { System.out.println("  [@PreDestroy] User"); }
        String hello() { return "user using " + order.getClass().getSimpleName(); }
    }
    static class Account {
        final String name;
        Account(String name) { this.name = name; System.out.println("  [ctor] Account(" + name + ")"); }
    }
    @Configuration static class AppConfig {
        @Bean Account defaultAccount() { return new Account("default"); }
        @Bean Account anotherAccount() { return new Account("another"); }
    }

    static class Container {
        final Map<Class<?>, Object> singletons = new LinkedHashMap<>();
        final Set<Class<?>> known = new LinkedHashSet<>();
        final List<Object> beans = new ArrayList<>();

        void start(List<Class<?>> scan) throws Exception {
            for (Class<?> c : scan) if (c.isAnnotationPresent(Component.class)) known.add(c);
            for (Class<?> c : known)                                   // eager: singletons that are not lazy/prototype
                if (!c.isAnnotationPresent(Lazy.class) && !c.isAnnotationPresent(Prototype.class)) get(c);
            for (Class<?> c : scan) if (c.isAnnotationPresent(Configuration.class)) {
                Object cfg = c.getDeclaredConstructor().newInstance();
                for (Method m : c.getDeclaredMethods()) if (m.isAnnotationPresent(Bean.class)) {
                    m.setAccessible(true); beans.add(m.invoke(cfg));  // @Bean: YOU construct, the container registers
                }
            }
        }
        @SuppressWarnings("unchecked") <T> T get(Class<T> type) throws Exception {
            boolean proto = type.isAnnotationPresent(Prototype.class);
            if (!proto && singletons.containsKey(type)) return (T) singletons.get(type);
            T bean = type.getDeclaredConstructor().newInstance();               // 1. construct
            for (Field f : type.getDeclaredFields()) if (f.isAnnotationPresent(Autowired.class)) {
                f.setAccessible(true); f.set(bean, get(f.getType()));           // 2. inject dependencies
            }
            for (Method m : type.getDeclaredMethods()) if (m.isAnnotationPresent(PostConstruct.class)) {
                m.setAccessible(true); m.invoke(bean);                          // 3. @PostConstruct
            }
            if (!proto) singletons.put(type, bean);
            return bean;
        }
        void close() throws Exception {
            List<Object> rev = new ArrayList<>(singletons.values()); Collections.reverse(rev);
            for (Object b : rev) for (Method m : b.getClass().getDeclaredMethods())
                if (m.isAnnotationPresent(PreDestroy.class)) { m.setAccessible(true); m.invoke(b); }   // 4. @PreDestroy
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("1. container starting");
        Container ctx = new Container();
        ctx.start(List.of(User.class, Order.class, Invoice.class, AppConfig.class));
        System.out.println("2. startup finished, singletons: " + ctx.singletons.size() + ", @Bean objects: " + ctx.beans.size());
        System.out.println("3. using the User bean: " + ctx.get(User.class).hello());
        System.out.println("4. first request for Invoice (lazy):");
        ctx.get(Invoice.class);
        System.out.println("5. same Invoice again? " + (ctx.get(Invoice.class) == ctx.get(Invoice.class)));
        System.out.println("6. closing the context:");
        ctx.close();
        // 1. container starting
        //   [ctor] User, order injected yet? false          <- constructor runs BEFORE injection
        //   [ctor] Order                                     <- Order created because User needs it
        //   [@PostConstruct] User, order injected? true      <- injection done, then PostConstruct
        //   [ctor] Account(default)                          <- two @Bean methods = two Account objects
        //   [ctor] Account(another)
        // 2. startup finished, singletons: 2, @Bean objects: 2   <- Invoice (lazy) and Cart (prototype) not created
        // 3. using the User bean: user using Order
        // 4. first request for Invoice (lazy):
        //   [ctor] Invoice (lazy)                            <- created on first use
        // 5. same Invoice again? true                        <- still one shared singleton
        // 6. closing the context:
        //   [@PreDestroy] User
    }
}
```

### 2. Singleton versus prototype

A prototype bean is a new object per request, and the container does not call its `@PreDestroy`:

```java title="ProtoDemo.java" showLineNumbers
public class ProtoDemo {
    public static void main(String[] a) throws Exception {
        MiniBeans.Container c = new MiniBeans.Container();
        MiniBeans.Cart x = c.get(MiniBeans.Cart.class), y = c.get(MiniBeans.Cart.class);
        System.out.println("singleton Order same? " + (c.get(MiniBeans.Order.class) == c.get(MiniBeans.Order.class)));
        System.out.println("prototype Cart same? " + (x == y));
        c.close();
        //   [ctor] Cart (prototype)
        //   [ctor] Cart (prototype)                          <- two requests, two constructions
        //   [ctor] Order                                     <- one construction, shared afterwards
        // singleton Order same? true
        // prototype Cart same? false
    }
}
```

### 3. Reading the output as the lifecycle

| Printed line | Lifecycle step it proves |
|---|---|
| `[ctor] User, order injected yet? false` | Construction happens first; field injection has not run |
| `[ctor] Order` right after it | Dependencies are created on demand when a bean needs them |
| `[@PostConstruct] User, order injected? true` | `@PostConstruct` runs after injection, before the bean is used |
| `singletons: 2` but `Invoice` / `Cart` missing | Lazy and prototype beans are not created at startup |
| `[@PreDestroy] User` after `close()` | Cleanup runs when the context closes |

### 4. `@Component` with a no-argument constructor

```java title="User.java (@Component)" showLineNumbers
@Component
public class User {
    String username;
    String email;

    public String getUsername() { return username; }
    public void setUsername(String username) { this.username = username; }
    public String getEmail() { return email; }
    public void setEmail(String email) { this.email = email; }
}
// Spring calls new User(): fine, there is an implicit no-arg constructor.
```

### 5. The failing case and the `@Bean` fix

```java title="❌ @Component with a constructor Spring cannot satisfy" showLineNumbers
@Component
public class User {
    String username;
    String email;

    // error-next-line
    public User(String username, String email) {      // ❌ no bean of type String exists
        this.username = username;
        this.email = email;
    }
}
// APPLICATION FAILED TO START
// Parameter 0 of constructor in ...User required a bean of type 'java.lang.String' that could not be found.
```

```java title="✅ The class becomes plain; AppConfig builds the bean" showLineNumbers
public class User {                                   // no @Component any more
    String username;
    String email;

    public User(String username, String email) {
        this.username = username;
        this.email = email;
    }
    // getters and setters
}

@Configuration
public class AppConfig {

    // success-next-line
    @Bean
    public User createUserBean() {
        return new User("defaultusername", "defaultemail");   // YOU supply the constructor arguments
    }
}
```

### 6. Two `@Bean` methods of the same type

```java title="AppConfig.java (two User beans)" showLineNumbers
@Configuration
public class AppConfig {

    @Bean
    public User createUserBean() {
        return new User("defaultusername", "defaultemail");
    }

    @Bean
    public User createAnotherUserBean() {
        return new User("anotherUsername", "anotheremail");
    }
}
// Two beans named createUserBean and createAnotherUserBean.
// Injecting a single "User" now needs @Primary or @Qualifier("createUserBean"),
// otherwise: NoUniqueBeanDefinitionException.
```

### 7. Lazy beans and injection

```java title="User.java and Order.java" showLineNumbers
@Component
public class User {

    @Autowired
    Order order;                                      // field injection (covered next page)

    public User() {
        System.out.println("initializing user");
    }
}

@Lazy
@Component
public class Order {

    public Order() {
        System.out.println("Lazy: initializing Order");
    }
}
// Startup log: initializing user, then "Lazy: initializing Order" (created because User needs it),
// both printed BEFORE "Tomcat started on port 8080".
```

### 8. `@PostConstruct` and `@PreDestroy`

```java title="User.java (lifecycle callbacks)" showLineNumbers
import jakarta.annotation.PostConstruct;      // Spring Boot 3 (Boot 2 used javax.annotation)
import jakarta.annotation.PreDestroy;

@Component
public class User {

    @Autowired
    Order order;

    public User() {
        System.out.println("initializing user");
    }

    // highlight-next-line
    @PostConstruct
    public void initialize() {
        System.out.println("Post Construct initialized");    // order is injected here
    }

    // highlight-next-line
    @PreDestroy
    public void preDestroy() {
        System.out.println("Bean is about to destroy, in PreDestroyMethod");
    }
}

@SpringBootApplication
public class SpringbootApplication {
    public static void main(String[] args) {
        ConfigurableApplicationContext context = SpringApplication.run(SpringbootApplication.class, args);
        context.close();                              // triggers @PreDestroy (a normal shutdown does too)
    }
}
// initializing user
// Post Construct initialized
// ... Started SpringbootApplication in ... seconds
// Bean is about to destroy, in PreDestroyMethod
```

## 🧪 Predict the Output

<Predict n="1" title="Is the field set inside the constructor?" output="[ctor] User, order injected yet? false">

```java
@Component static class User {
    @Autowired Order order;
    User() { System.out.println("[ctor] User, order injected yet? " + (order != null)); }
}
```

Field injection happens after the constructor returns, so inside the constructor `order` is still `null`. Using it there would throw a `NullPointerException`. Constructor injection or `@PostConstruct` is the fix.

</Predict>

<Predict n="2" title="The same check in @PostConstruct" output="[@PostConstruct] User, order injected? true">

```java
@PostConstruct void init() { System.out.println("[@PostConstruct] User, order injected? " + (order != null)); }
```

`@PostConstruct` runs after the constructor **and** after dependency injection, so the field is populated. This is exactly why the annotation exists: initialisation code that needs collaborators.

</Predict>

<Predict n="3" title="Two @Bean methods of one type" output="@Bean objects: 2 (and two Account constructor lines)">

```java
@Configuration static class AppConfig {
    @Bean Account defaultAccount() { return new Account("default"); }
    @Bean Account anotherAccount() { return new Account("another"); }
}
```

Each `@Bean` method produces one bean, so the container holds two `Account` objects. Both constructors print at startup. A later request to inject a single `Account` would be ambiguous without `@Primary` or `@Qualifier`.

</Predict>

<Predict n="4" title="A lazy bean at startup" output="no Invoice constructor line during startup; it appears only on first use">

```java
@Lazy @Component static class Invoice {
    Invoice() { System.out.println("[ctor] Invoice (lazy)"); }
}
// startup only, nothing asks for an Invoice yet
```

Eager singletons are created while the context starts; a `@Lazy` bean is skipped. The constructor line appears the first time another bean needs an `Invoice` or the code requests one from the context.

</Predict>

<Predict n="5" title="Singleton versus prototype identity" output="singleton Order same? true and prototype Cart same? false">

```java
System.out.println(ctx.get(Order.class) == ctx.get(Order.class));   // singleton
System.out.println(ctx.get(Cart.class)  == ctx.get(Cart.class));    // prototype
```

A singleton is built once and shared, so the references are equal. A prototype is built per request, so two requests produce two different objects (two `[ctor] Cart` lines).

</Predict>

<Predict n="6" title="When does @PreDestroy run?" output="after context close, which is after the Started line; the web server stops first">

```java
ConfigurableApplicationContext context = SpringApplication.run(SpringbootApplication.class, args);
context.close();
// bean User has a @PreDestroy method that prints "Bean is about to destroy, in PreDestroyMethod"
```

`run` returns once the application has started, and `close()` then shuts the context down: the server stops and the singleton beans' `@PreDestroy` methods run, so the message is the last line of the log. Without the explicit `close()` it would run later, on a normal shutdown through Spring's shutdown hook.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From bean to lifecycle">
<Rung q="What is a bean?">

A Java object instantiated, wired and managed by the Spring IoC container (`ApplicationContext`). Objects created with `new` are not beans and get no injection or callbacks.

</Rung>
<Rung q="How can you create a bean, and why did the notes need @Bean?">

With `@Component` (or a stereotype), where Spring calls the constructor, or with a `@Bean` method in a `@Configuration` class, where you call it. A `@Component` whose constructor needs values such as strings fails at startup because Spring has no beans for them; `@Bean` lets you supply them.

</Rung>
<Rung q="How does Spring find beans, and when are they created?">

`@ComponentScan` (inside `@SpringBootApplication`) scans the main package tree, plus explicit `@Bean` methods. Singletons are created eagerly at startup; prototypes and `@Lazy` beans on demand.

</Rung>
<Rung q="Walk through the lifecycle and say where you would put initialisation code.">

Container starts, construct, inject, `@PostConstruct`, use, `@PreDestroy`, destroy. Initialisation that needs injected dependencies goes in `@PostConstruct`, because with field injection the constructor runs before injection. Cleanup goes in `@PreDestroy`.

</Rung>
<Rung q="What else participates in initialisation, and why is @Transactional not active inside @PostConstruct?">

After injection come the Aware callbacks, `BeanPostProcessor` before-hooks, `@PostConstruct`, `afterPropertiesSet` and `initMethod`, then the after-hooks. Proxies for `@Transactional`, `@Async` and AOP are created in the after-initialisation hook, so the proxy does not exist yet while `@PostConstruct` runs, and the transactional behaviour is not applied there.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Application fails to start after adding a constructor]
**Symptom:** after adding `User(String username, String email)` to a `@Component` class the application stops with APPLICATION FAILED TO START.
**Why:** Spring instantiates `@Component` classes itself and resolves each constructor parameter as a bean. No bean of type `String` exists, so the parameter cannot be satisfied.
**Fix:** remove `@Component` and create the object in a `@Bean` method inside a `@Configuration` class, passing the values (ideally read from configuration properties), or inject real collaborators instead of raw values.
**Prevention:** use `@Component` for classes whose dependencies are other beans and `@Bean` for objects built from configuration values; keep a startup smoke test (`@SpringBootTest`) in CI so wiring errors never reach production.
:::

:::incident[NullPointerException in the constructor of a service]
**Symptom:** startup crashes with a `NullPointerException` thrown from a bean's constructor that reads an `@Autowired` field to warm a cache.
**Why:** with field injection the container calls the constructor first and injects fields afterwards, so the field is still `null` while the constructor runs.
**Fix:** move the logic to a `@PostConstruct` method, or switch to constructor injection so the dependency is a constructor parameter.
**Prevention:** prefer constructor injection (final fields, no half-built objects) and keep constructors free of logic that depends on collaborators.
:::

:::incident[Two beans of the same type break a previously working app]
**Symptom:** after a teammate adds a second `@Bean` method returning the same type, startup fails with `NoUniqueBeanDefinitionException` wherever that type is injected.
**Why:** each `@Bean` method creates a separate bean, so a single-valued injection point now has two candidates.
**Fix:** mark the intended default with `@Primary`, or select by `@Qualifier` at the injection point.
**Prevention:** give multi-instance beans distinct names or wrapper types, and cover the wiring with a context-load test.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"Explain the Spring bean lifecycle."** Container starts, the bean is constructed, dependencies are injected, `@PostConstruct` runs, the bean is used, `@PreDestroy` runs on shutdown and the bean is destroyed. Know that the constructor runs before field injection.
:::

- **`new` is not a bean.** No injection, no proxies, no callbacks.
- **`@Component` needs a satisfiable constructor.** Raw `String` or `int` parameters break startup; use `@Bean`.
- **Two `@Bean` methods of one type** make two beans and an ambiguous injection (`NoUniqueBeanDefinitionException`) unless `@Primary` or `@Qualifier` is used.
- **Scanning boundary.** Only the main class's package tree is scanned by default.
- **Eager singletons fail fast;** lazy beans fail at first use, possibly under load.
- **`@Lazy` is not prototype.** Lazy delays one shared instance; prototype is one instance per request.
- **Constructor before injection.** Do not read `@Autowired` fields in the constructor.
- **No `@PreDestroy` for prototypes,** and none on `kill -9`.
- **Jakarta imports.** Boot 3 uses `jakarta.annotation.*`, Boot 2 used `javax.annotation.*`.
- **No `@Transactional` in `@PostConstruct`.** The proxy is created later.
- **A missing bean definition is an error, not a trigger to create one.** Only lazy or prototype *registered* beans are created on demand.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Beans and the container**
- 🔴 A bean is an object managed by the Spring IoC container (`ApplicationContext`); the container creates, wires and destroys beans.
- 🔴 Two ways to create a bean: `@Component` (class, Spring builds it) and `@Bean` (method in `@Configuration`, you build it).
- 🔴 `@Component` fails if the constructor needs values Spring has no bean for (such as `String`); `@Bean` fixes that.
- 🟠 Two `@Bean` methods of the same type give two beans; disambiguate with `@Primary` or `@Qualifier`.
- 🟠 `@Bean` also turns third-party classes into beans; the bean name defaults to the method name.

**Discovery and timing**
- 🔴 Spring finds beans via `@ComponentScan` (main package tree, built into `@SpringBootApplication`) and explicit `@Bean` definitions.
- 🔴 Eager: created at startup (singleton, the default). Lazy: created on first use (`@Lazy`, prototype scope).
- 🟠 Eager fails fast; lazy saves startup time but defers errors.

**Lifecycle**
- 🔴 Order: container starts, construct, inject dependencies, `@PostConstruct`, use, `@PreDestroy`, destroy.
- 🔴 With field injection, the constructor runs before injection; use `@PostConstruct` for init logic.
- 🔴 `@PreDestroy` runs when the context closes (normal shutdown hook); not for prototypes, not on `kill -9`.
- 🟠 Boot 3 imports: `jakarta.annotation.PostConstruct` and `PreDestroy`.
- 🟡 Internals: bean definitions are built first; `BeanPostProcessor`s run around init and create proxies after `@PostConstruct`; `@Configuration` classes are CGLIB-proxied so `@Bean` calls return singletons.

:::speak[Explain the Spring bean lifecycle and how beans are created]
A bean is simply an object that the Spring IoC container creates and manages. I define one in two ways: annotate a class with @Component, and Spring instantiates it by calling the constructor, or write a @Bean method in a @Configuration class when I need to supply constructor values or build a third-party object. Spring finds them through component scanning, which Boot starts at the main class's package, plus the explicit @Bean methods. Singleton beans are created eagerly at startup, so wiring errors fail fast, while prototype and @Lazy beans are created on first use. The lifecycle is: the container starts and loads configuration, constructs the bean, injects its dependencies, then calls my @PostConstruct method, after which the bean is used. On shutdown the @PreDestroy method runs and the bean is destroyed. The important detail is that with field injection the constructor runs before injection, so any initialisation that needs collaborators belongs in @PostConstruct, or I use constructor injection.
:::

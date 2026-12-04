---
title: "Controller-Layer Annotations"
sidebar_position: 3
---

:::tip[TL;DR (30-Second Interview Pitch)]
The controller layer is declared with annotations. **`@RestController`** (= `@Controller` + `@ResponseBody`) marks a class that handles HTTP and writes return values straight into the response body. **`@RequestMapping`** (and shortcuts like `@GetMapping`) maps a URL to a class or method, **`@RequestParam`** binds query parameters, **`@PathVariable`** binds values inside the path, **`@RequestBody`** turns the JSON body into a Java object, and **`ResponseEntity`** lets you control the whole response: status, headers and body. Spring converts the raw strings to your parameter types automatically, and you can customise that with an `@InitBinder` and a `PropertyEditor` or `Converter`.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Maven and Its Lifecycle](./02-maven-and-lifecycle.md).
**This page:** the controller-layer annotations (Concept && Coding lecture 4, both the typed slides and the handwritten notes).
**Next:** [Bean and Its Lifecycle](./04-bean-and-lifecycle.md).
:::

## 🧭 Start Here

In the layered architecture from the first page, the **controller** is the entry point: it is the class that receives an HTTP request, decides which Java method should handle it, hands that method the pieces of the request it needs, and turns the method's result into an HTTP response. Spring MVC does almost all of that work for you, and you steer it entirely with annotations. This page is the vocabulary of that steering.

The annotations fall into three jobs. Some **declare what a class is** (`@Controller`, `@RestController`). Some **map a request to a method** (`@RequestMapping` and its relatives). And some **bind the parts of a request to method parameters** (`@RequestParam` for the query string, `@PathVariable` for the URL path, `@RequestBody` for the JSON body), with `@ResponseBody` and `ResponseEntity` on the way back out. Underneath, one idea repeats: the HTTP request arrives as plain text, and Spring *converts* it into the Java types your method declares.

Each chapter below takes one annotation, shows the request that reaches it, and states what happens when the request is wrong (missing parameter, bad number, malformed JSON), because those failure behaviours are exactly what interviewers probe.

| New concept | One-line meaning |
|---|---|
| **`@Controller`** | Marks a class as a web controller; it is a `@Component`, so Spring creates it as a bean |
| **`@RestController`** | `@Controller` + `@ResponseBody`: every method returns data, not a view name |
| **`@ResponseBody`** | Serialise the method's return value into the HTTP response body |
| **`@RequestMapping`** | Map a web request (path, HTTP method, content types) to a class or method |
| **`@RequestParam`** | Bind a query parameter (`?firstName=...`) to a method parameter |
| **`@PathVariable`** | Bind a value from the URL path (`/fetchUser/Prabhu`) to a method parameter |
| **`@RequestBody`** | Bind the HTTP request body (usually JSON) to a Java object |
| **`ResponseEntity`** | An object representing the entire HTTP response: status, headers, body |
| **Data binding / type conversion** | Spring turning request strings into `int`, enums, objects and so on |
| **`PropertyEditor` / `@InitBinder`** | The older hook for custom String-to-object conversion, registered per controller |

:::analogy[A hotel front desk]
The URL is the guest's request at the front desk. `@RequestMapping` is the desk's routing sheet ("room service goes to extension 3"). `@RequestParam` and `@PathVariable` are the details the guest writes on the form or says in the lobby ("room 204, two pillows"). `@RequestBody` is the sealed envelope the guest hands over. `ResponseEntity` is the full reply you give back: the answer, the tone and a receipt, not just the words.
:::

## 🔴 1. `@Controller`, `@RestController` and `@ResponseBody`

`@Controller` tells Spring that a class is responsible for handling incoming HTTP requests. If you open its source you find that it is itself annotated with `@Component` (the `@Target(TYPE)`, `@Retention(RUNTIME)` and `@Documented` meta-annotations are plumbing), and it uses `@AliasFor` so that `@Controller("name")` sets the bean name. That one fact explains why a controller needs no extra registration: it is a stereotype of `@Component`, so component scanning creates it as a bean, which is exactly the "`@Controller`, `@Service` etc. all tell Spring to create a bean" point from the previous page.

What a controller method returns depends on a second annotation. A plain `@Controller` is built for **server-side rendered pages**: the returned `String` is interpreted as the **name of a view** (a template), and Spring tries to resolve and render it. `@ResponseBody` reverses that. It denotes that the return value of the method should be **serialised straight into the HTTP response body**, so the string, or the object turned into JSON, is the response and no view resolution happens. If you forget it on a plain `@Controller`, Spring treats your return value as a view name and tries to render a page that does not exist.

`@RestController` is simply the convenience that removes the repetition: **`@RestController` = `@Controller` + `@ResponseBody`**. Every method in the class behaves as if it carried `@ResponseBody`. For a REST API (which is what Spring Boot back-ends mostly are) `@RestController` is almost always the right choice. The response format comes from the return type: a `String` is written as text, and an object is converted to JSON by Jackson, as chapter 5 explains.

| | `@Controller` | `@RestController` |
|---|---|---|
| Composition | `@Component` stereotype | `@Controller` + `@ResponseBody` |
| Returned `String` means | A **view name** to resolve and render | The **response body** itself |
| Returned object | Added to the model for the view | Serialised to JSON (or the negotiated format) |
| Typical use | Server-rendered HTML (Thymeleaf, JSP) | REST / JSON APIs |

:::tip[🎯 Interview angle]
**"What is the difference between @Controller and @RestController?"** `@Controller` marks a web controller whose methods normally return view names for server-side rendering. `@RestController` is `@Controller` plus `@ResponseBody`, so every return value is written directly to the response body (JSON for objects). Use `@RestController` for APIs; with a plain `@Controller` you must add `@ResponseBody` per method or the string is treated as a view name.
:::

## 🔴 2. `@RequestMapping`: Mapping Requests to Handlers

`@RequestMapping` maps a **web request to its handler class or its handler method**, and the level where you put it changes its meaning. On a **class**, it supplies the **common path prefix** for every method in that class. On a **method**, it supplies the **specific path** (and any other conditions) for that one request. Spring joins the two, so a class mapped to `/api/` and a method mapped to `/fetchUser` answers at `/api/fetchUser`; the doubled slash is normalised.

The annotation has several attributes, each of them a *condition* the request must satisfy to be routed to this method. Every condition you add narrows the match.

| Attribute | Meaning |
|---|---|
| `value` / `path` | The URL path(s). They are aliases of each other (declared with `@AliasFor`), so `@RequestMapping("/x")` and `path = "/x"` are the same |
| `method` | The HTTP method(s), such as `RequestMethod.GET` |
| `consumes` | The `Content-Type` the request must carry (for example `application/json`) |
| `produces` | The media type of the response, matched against the request's `Accept` header |
| `params` | Request parameters that must be present (or have a value) |
| `headers` | Request headers that must be present (or have a value) |
| `name` | A name for the mapping (used for documentation and URL building) |

The example from the notes puts the most common ones together:

```java
@RequestMapping(path = "/fetchUser", method = RequestMethod.GET,
                consumes = "application/json", produces = "application/json")
```

This method is selected only for a **GET** to `/fetchUser` whose `Content-Type` is JSON and whose `Accept` allows JSON. The failure modes are worth knowing because they show up as specific status codes: a path with no match gives **404**, a path that exists but with the wrong HTTP method gives **405 Method Not Allowed**, a `consumes` mismatch gives **415 Unsupported Media Type**, and a `produces` mismatch gives **406 Not Acceptable**.

Writing `method = RequestMethod.GET` everywhere is noisy, so Spring provides **composed shortcuts**: `@GetMapping`, `@PostMapping`, `@PutMapping`, `@DeleteMapping` and `@PatchMapping`. Each is just `@RequestMapping` with the `method` filled in (`@GetMapping("/x")` is `@RequestMapping(path = "/x", method = GET)`). Use `@RequestMapping` on the class for the shared prefix and the shortcuts on the methods, which is the style of the examples on this page.

The `@Mapping` meta-annotation in the notes' list marks `@RequestMapping` as a mapping annotation for Spring's infrastructure, and `@Reflective(ControllerMappingReflectiveProcessor.class)` is metadata added in Spring 6 so that **GraalVM native images** know to keep these methods reachable by reflection. Both are internals; you do not use them directly.

:::tip[🎯 Interview angle]
**"What does @RequestMapping do and what happens at class level versus method level?"** It maps incoming web requests to a handler class or method using path, HTTP method, consumes, produces, params and headers. On a class it provides the common base path; on a method the specific path, and Spring concatenates them. `@GetMapping`, `@PostMapping` and friends are shortcuts that preset the HTTP method.
:::

## 🔴 3. `@RequestParam`: Binding Query Parameters

A **query parameter** is the part of a URL after the `?`, written as `name=value` pairs joined with `&`. In `http://localhost:8080/api/fetchUser?firstName=SHRAYANSH&lastName=JAIN&age=32` the **path** is `/api/fetchUser` and there are three parameters. `@RequestParam` binds each parameter to a method parameter by name:

```java
@GetMapping(path = "/fetchUser")
public String getUserDetails(@RequestParam(name = "firstName") String firstName,
                             @RequestParam(name = "lastName", required = false) String lastName,
                             @RequestParam(name = "age") int age) { ... }
```

Three behaviours matter. **By default `required = true`**, so if the parameter is absent the method is **not invoked**: Spring answers **400 Bad Request** (it raises `MissingServletRequestParameterException`). With **`required = false`** an absent parameter is simply passed as **`null`**; you can instead supply `defaultValue = "..."`, which also makes the parameter optional. And if you make an optional parameter a **primitive** (`int`), an absent value cannot be `null`, so Spring fails with an `IllegalStateException` (a 500); use `Integer` or a `defaultValue` for optional numbers.

Everything in a URL is text, yet the method above takes an `int`. The framework **automatically converts** the string to the declared type. The types supported out of the box include primitives (`int`, `long`, `float`, `double`, `boolean`), their wrapper classes (`Integer`, `Long`, ...), `String` itself (no conversion), **enums** (matched by name) and, through a registered converter, **your own object types**. If conversion fails (`age=abc`) Spring answers **400** with a `MethodArgumentTypeMismatchException`; the controller never sees the bad value.

The older way to teach Spring a custom conversion is a **`PropertyEditor`**, registered in an **`@InitBinder`** method of the controller. The notes' example normalises the first name:

```java
@InitBinder
protected void initBinder(WebDataBinder binder) {
    binder.registerCustomEditor(String.class, "firstName", new FirstNamePropertyEditor());
}

public class FirstNamePropertyEditor extends PropertyEditorSupport {
    @Override
    public void setAsText(String text) throws IllegalArgumentException {
        setValue(text.trim().toLowerCase());
    }
}
```

`@InitBinder` runs before binding for requests to *this* controller; `registerCustomEditor(String.class, "firstName", ...)` says "for a `String` parameter named `firstName`, run this editor". When `firstName=  SHRAYANSH ` arrives, `setAsText` receives the raw text and calls `setValue` with the cleaned value, so the controller receives `shrayansh`. The "Predict the Output" section runs exactly this class.

<RuleCard name="Request parameter defaults" tag="@RequestParam" why="Silent nulls and surprise 400s come from forgetting these three defaults." remember="Required by default, null if optional">

`required = true` is the default: absent means **400** and the method is not called. `required = false` means absent becomes `null`. A primitive parameter cannot be null, so optional numbers need the wrapper type or a `defaultValue`.

</RuleCard>

:::tip[🎯 Interview angle]
**"How does @RequestParam work, and what if the parameter is missing or the wrong type?"** It binds a query parameter to a method parameter by name and converts the string to the declared type (primitives, wrappers, enums, custom types). It is required by default: a missing parameter gives 400 and the method is not invoked; `required = false` passes null, and `defaultValue` supplies a fallback. A value that cannot be converted, such as `age=abc`, also gives 400.
:::

## 🔴 4. `@PathVariable`: Values Inside the URL Path

Where `@RequestParam` reads the query string, **`@PathVariable`** extracts values from the **path itself** and binds them to a method parameter. You declare a placeholder in curly braces inside the mapping, and name it in the annotation:

```java
@GetMapping(path = "/fetchUser/{firstName}")
public String getUserDetails(@PathVariable(value = "firstName") String firstName) { ... }
```

A request to `/api/fetchUser/Prabhu` matches, and `firstName` receives `Prabhu`. The same string-to-type conversion as for query parameters applies (a `{id}` placeholder bound to a `Long` converts `/payments/7` to `7L`).

The two styles are for different purposes, and choosing correctly is a design point interviewers like. A **path variable identifies a resource** (`/users/42`, `/payments/7`); a **request parameter modifies or filters the request** (`/users?role=admin&page=2`). In a RESTful API you identify the thing with the path and filter, sort and paginate with query parameters. Unlike `@RequestParam`, a path variable is part of the URL structure, so it is **always required**: `/fetchUser/` with nothing after the slash simply does not match the mapping (404).

| | `@PathVariable` | `@RequestParam` |
|---|---|---|
| Reads from | The URL path (`/users/42`) | The query string (`?role=admin`) |
| Declared in mapping | Yes, as a placeholder `/users/{id}` | No |
| Optional? | No (path must match) unless you declare separate mappings or `required = false` | Yes, via `required = false` or `defaultValue` |
| Typical meaning | **Which** resource | **How** to filter, sort or page |

:::tip[🎯 Interview angle]
**"@PathVariable versus @RequestParam: when do you use which?"** Use `@PathVariable` to identify a specific resource (`/orders/42`) because the value is part of the URL structure and always present. Use `@RequestParam` for optional filtering, sorting and paging (`/orders?status=PAID&page=2`). Both convert the raw string to the declared Java type.
:::

## 🔴 5. `@RequestBody`: Binding the HTTP Body to an Object

For `POST`, `PUT` and `PATCH` requests the data normally travels in the **request body**, usually as JSON, not in the URL. **`@RequestBody`** tells Spring to take that body and bind it to a Java object parameter. Spring reads the `Content-Type` header, picks an **`HttpMessageConverter`** that can handle it (for JSON, the Jackson one), and deserialises the text into your class.

```java
@PostMapping(path = "/saveUser")
public String getUserDetails(@RequestBody User user) {
    return "User created " + user.getUsername() + ":" + user.getEmail();
}
```

The JSON field names must match the Java properties, and when they do not you tell Jackson with `@JsonProperty`. In the notes' `User` class the field is annotated `@JsonProperty("user_name")`, so the JSON key `user_name` is bound to the Java field `username`. The request that exercises it is:

```bash
curl --location --request POST 'http://localhost:8080/api/saveUser' \
  --header 'Content-Type: application/json' \
  --data-raw '{ "user_name": "Shrayansh", "email": "sjxyztest@gmail.com" }'
```

Two details protect you in interviews. First, the **`Content-Type: application/json` header is required**; without it Spring finds no converter for the body and answers **415 Unsupported Media Type**. Second, a body that is not valid JSON, or whose types do not fit, fails with **400 Bad Request** before your method runs. A method may have only **one** `@RequestBody` parameter, since the body stream can be read once. For validation you add `@Valid` next to it (covered in the web-layer pages).

Note the symmetry with the response side: on the way out, `@ResponseBody` (inside `@RestController`) uses the same message converters to *serialise* your return object to JSON.

:::tip[🎯 Interview angle]
**"How does @RequestBody turn JSON into an object?"** Spring checks the request's Content-Type, selects an `HttpMessageConverter` (Jackson for JSON) and deserialises the body into the parameter type. Field names must match or be mapped with `@JsonProperty`. A missing or wrong Content-Type gives 415, malformed JSON gives 400, and only one `@RequestBody` per method is allowed.
:::

## 🔴 6. `ResponseEntity`: Controlling the Whole Response

When a method simply returns a `String` or an object, Spring answers **200 OK** with default headers. Often that is not enough: creating a resource should return **201 Created** with a `Location` header, a missing resource should return **404**, and some endpoints need custom headers. **`ResponseEntity<T>`** represents the **entire HTTP response**, status, headers and body together, so you return it from the method and Spring writes exactly that.

```java
@GetMapping(path = "/fetchUser")
public ResponseEntity<String> getUserDetails(@RequestParam(name = "firstName") String firstName) {
    String output = "Fetched User details of " + firstName;
    return ResponseEntity.status(HttpStatus.OK).body(output);
}
```

`ResponseEntity.status(...)` starts a builder; `.body(...)` supplies the payload and builds the response. There are shortcuts for the common statuses: `ResponseEntity.ok(body)`, `ResponseEntity.created(uri).body(body)`, `ResponseEntity.noContent().build()` and `ResponseEntity.notFound().build()`. You can also add headers with `.header(name, value)`. The generic type `T` is the body type and is serialised by the same message converters as before.

A returned `ResponseEntity` is handled just like `@ResponseBody` (no view resolution), so it works in both `@Controller` and `@RestController`. The alternative for a *fixed* status is the `@ResponseStatus(HttpStatus.CREATED)` annotation on the method, which is simpler but cannot vary the status or headers per request. Choose `ResponseEntity` when the status depends on the outcome. A fuller treatment of status codes and error responses has its own page in the web-layer group.

| | Return a plain object | `@ResponseStatus` on the method | `ResponseEntity<T>` |
|---|---|---|---|
| Status | Always 200 | One fixed status | Any status, decided at run time |
| Headers | Defaults only | Defaults only | Fully controllable |
| Body | Yes | Yes | Yes |
| Use when | Simple success path | Fixed status such as 201 | Status or headers vary by outcome |

:::tip[🎯 Interview angle]
**"Why use ResponseEntity instead of returning the object?"** Returning the object always yields 200 with default headers. `ResponseEntity` represents the whole HTTP response, so I can set the status (201, 404, 204), add headers such as `Location`, and still supply the body, deciding all three at run time.
:::

## ⚙️ Going Deeper (How Spring MVC Processes These Annotations)

### 🔴 Who reads the annotations

At startup, `RequestMappingHandlerMapping` scans every bean for `@RequestMapping` (and composed) annotations and builds a **routing table** from path/method/consumes/produces conditions to handler methods. When a request reaches `DispatcherServlet` (first page), the handler mapping looks the request up in that table, and `RequestMappingHandlerAdapter` then invokes the chosen method. Mapping is therefore resolved once, at startup, not by reflection on every request.

### 🔴 Argument resolvers and message converters

The adapter fills each method parameter using **`HandlerMethodArgumentResolver`s**, one per annotation: `@RequestParam` and `@PathVariable` have their own resolvers, and `@RequestBody` / `@ResponseBody` are handled by a resolver that delegates to **`HttpMessageConverter`s**. The Jackson converter is what reads and writes JSON. This is why the same annotations work with any media type for which a converter exists.

### 🟠 The data binder and conversion

String-to-type conversion goes through the **`WebDataBinder`** (created per request) and Spring's `ConversionService`. `@InitBinder` customises that binder for one controller. Two caveats: a `PropertyEditor` is **not thread-safe** (it holds the value in an instance field), so Spring creates a *new editor per binder*, which is why you register an instance inside `@InitBinder` rather than as a singleton bean. The modern, stateless alternatives are **`Converter<S,T>`** and **`Formatter<T>`**, registered once for the whole application (through `WebMvcConfigurer.addFormatters`), and they are the better choice for a new project.

### 🟠 Parameter names and the `-parameters` flag

If you write `@RequestParam String firstName` without `name`, Spring needs the real parameter name at run time. Spring Framework 6.1 (Boot 3.2) relies on the compiler's `-parameters` option for that and no longer reads local-variable debug information. `spring-boot-starter-parent` turns the option on for you, but a project with its own compiler settings breaks with *"Name for argument of type ... not specified"*. Writing the name explicitly, as the examples here do, is the portable habit.

### 🟡 Composed annotations and `@AliasFor`

`@RestController` is a *composed annotation*: Spring merges the annotations on an annotation, so `@RestController` is found when Spring looks for `@Controller`, and in turn for `@Component`. `@AliasFor` lets two attributes mean the same thing (`value` and `path` on `@RequestMapping`) and lets a composed annotation forward an attribute to its meta-annotation. This meta-annotation mechanism is how Spring built most of its stereotype and shortcut annotations.

:::danger[Interview Trap: a primitive optional parameter]
`@RequestParam(required = false) int age` does not mean "age is optional". When `age` is absent Spring has to pass `null` to a primitive and fails with an `IllegalStateException` (HTTP 500). Declare it as `Integer age`, or give a `defaultValue`.
:::

## 💻 Java Implementation

:::tip[Run it yourself]
Blocks 1 and 2 are plain Java: they were compiled and run on JDK 21 and the outputs are copied from the runs. They reproduce the *behaviour* of the annotations with a tiny reflection-based dispatcher, so you can see what Spring MVC does conceptually. Blocks 3 to 8 are Spring Boot code from your notes; they need Spring on the classpath, which the environment used to write this page could not download, so run them in your `learningspringboot` project (`mvn spring-boot:run`) and compare with the comments.
:::

### 1. A mini dispatcher: path joining, query binding, conversion, required, path variables

```java title="MiniMvc.java" showLineNumbers
import java.lang.annotation.*;
import java.lang.reflect.*;
import java.util.*;

public class MiniMvc {
    @Retention(RetentionPolicy.RUNTIME) @Target({ElementType.TYPE, ElementType.METHOD}) @interface RequestMapping { String value() default ""; }
    @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) @interface GetMapping { String value() default ""; }
    @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.PARAMETER) @interface RequestParam { String name(); boolean required() default true; }
    @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.PARAMETER) @interface PathVariable { String value(); }

    @RequestMapping("/api/")
    static class SampleController {
        @GetMapping("/fetchUser")
        public String getUserDetails(@RequestParam(name = "firstName") String firstName,
                                     @RequestParam(name = "lastName", required = false) String lastName,
                                     @RequestParam(name = "age") int age) {
            return "first=" + firstName + ", last=" + lastName + ", age=" + age;
        }
        @GetMapping("/fetchUser/{firstName}")
        public String byPath(@PathVariable("firstName") String firstName) {
            return "path variable firstName=" + firstName;
        }
    }

    // class-level + method-level path, double slashes normalised
    static String join(String a, String b) { return ("/" + a + "/" + b).replaceAll("/+", "/"); }

    // the String -> declared type conversion Spring does for you
    static Object convert(String raw, Class<?> type) {
        if (type == String.class) return raw;
        if (type == int.class || type == Integer.class) return Integer.parseInt(raw);
        throw new IllegalArgumentException("no converter for " + type);
    }

    static String dispatch(Object controller, String url) throws Exception {
        String path = url.contains("?") ? url.substring(0, url.indexOf('?')) : url;
        Map<String, String> query = new HashMap<>();
        if (url.contains("?")) for (String kv : url.substring(url.indexOf('?') + 1).split("&")) { String[] p = kv.split("="); query.put(p[0], p[1]); }
        String base = controller.getClass().getAnnotation(RequestMapping.class).value();
        for (Method m : controller.getClass().getDeclaredMethods()) {
            GetMapping g = m.getAnnotation(GetMapping.class);
            if (g == null) continue;
            String full = join(base, g.value());
            Map<String, String> vars = new HashMap<>();
            String[] pat = full.split("/"), act = path.split("/");
            if (pat.length != act.length) continue;
            boolean ok = true;
            for (int i = 0; i < pat.length; i++) {
                if (pat[i].startsWith("{")) vars.put(pat[i].substring(1, pat[i].length() - 1), act[i]);
                else if (!pat[i].equals(act[i])) ok = false;
            }
            if (!ok) continue;
            Parameter[] ps = m.getParameters();
            Object[] args = new Object[ps.length];
            for (int i = 0; i < ps.length; i++) {
                RequestParam rp = ps[i].getAnnotation(RequestParam.class);
                PathVariable pv = ps[i].getAnnotation(PathVariable.class);
                if (rp != null) {
                    String raw = query.get(rp.name());
                    // highlight-next-line
                    if (raw == null && rp.required()) return "400 Bad Request: missing '" + rp.name() + "'";
                    if (raw == null && ps[i].getType().isPrimitive()) return "500: cannot bind null to primitive '" + rp.name() + "'";
                    try { args[i] = raw == null ? null : convert(raw, ps[i].getType()); }
                    catch (NumberFormatException e) { return "400 Bad Request: type mismatch for '" + rp.name() + "'"; }
                } else if (pv != null) args[i] = convert(vars.get(pv.value()), ps[i].getType());
            }
            return "200 " + m.invoke(controller, args);
        }
        return "404 Not Found";
    }

    public static void main(String[] a) throws Exception {
        SampleController c = new SampleController();
        System.out.println("joined path : " + join("/api/", "/fetchUser"));           // joined path : /api/fetchUser
        for (String u : List.of(
                "/api/fetchUser?firstName=SHRAYANSH&lastName=JAIN&age=32",
                "/api/fetchUser?firstName=SHRAYANSH&age=32",
                "/api/fetchUser?lastName=JAIN&age=32",
                "/api/fetchUser?firstName=SHRAYANSH&age=abc",
                "/api/fetchUser/Prabhu",
                "/api/nothing"))
            System.out.println(u + "\n   -> " + dispatch(c, u));
        // /api/fetchUser?firstName=SHRAYANSH&lastName=JAIN&age=32
        //    -> 200 first=SHRAYANSH, last=JAIN, age=32
        // /api/fetchUser?firstName=SHRAYANSH&age=32
        //    -> 200 first=SHRAYANSH, last=null, age=32          (required = false gives null)
        // /api/fetchUser?lastName=JAIN&age=32
        //    -> 400 Bad Request: missing 'firstName'            (required by default)
        // /api/fetchUser?firstName=SHRAYANSH&age=abc
        //    -> 400 Bad Request: type mismatch for 'age'
        // /api/fetchUser/Prabhu
        //    -> 200 path variable firstName=Prabhu
        // /api/nothing
        //    -> 404 Not Found
    }
}
```

### 2. The `PropertyEditor` from your notes, run for real

`java.beans.PropertyEditorSupport` is part of the JDK, so this exact class from the notes can be executed without Spring:

```java title="PropEditor.java" showLineNumbers
import java.beans.PropertyEditorSupport;

public class PropEditor {
    static class FirstNamePropertyEditor extends PropertyEditorSupport {
        @Override
        public void setAsText(String text) throws IllegalArgumentException {
            // highlight-next-line
            setValue(text.trim().toLowerCase());
        }
    }

    public static void main(String[] a) {
        FirstNamePropertyEditor ed = new FirstNamePropertyEditor();
        ed.setAsText("  SHRAYANSH ");
        System.out.println("[" + ed.getValue() + "]");   // [shrayansh]
    }
}
```

### 3. A REST controller with `@RequestMapping`, `@RequestParam` and type conversion

```java title="SampleController.java" showLineNumbers
@RestController
@RequestMapping(value = "/api/")                         // class level: common prefix
public class SampleController {

    @GetMapping(path = "/fetchUser")                     // GET /api/fetchUser?firstName=...&age=...
    public String getUserDetails(@RequestParam(name = "firstName") String firstName,
                                 @RequestParam(name = "lastName", required = false) String lastName,
                                 @RequestParam(name = "age") int age) {     // "32" converted to int
        return "fetching and returning user details based on first name = " + firstName
                + ", lastName = " + lastName + " and age is = " + age;
    }
}
// GET /api/fetchUser?firstName=SHRAYANSH&lastName=JAIN&age=32  -> 200 with the text above
// GET /api/fetchUser?lastName=JAIN&age=32                       -> 400 (firstName is required)
// GET /api/fetchUser?firstName=A&age=abc                        -> 400 (type mismatch)
```

### 4. Registering a custom editor with `@InitBinder`

```java title="SampleController.java (with @InitBinder)" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class SampleController {

    @InitBinder
    protected void initBinder(WebDataBinder binder) {
        // highlight-next-line
        binder.registerCustomEditor(String.class, "firstName", new FirstNamePropertyEditor());
    }

    @GetMapping(path = "/fetchUser")
    public String getUserDetails(@RequestParam(name = "firstName") String firstName,
                                 @RequestParam(name = "lastName", required = false) String lastName,
                                 @RequestParam(name = "age") int age) {
        return "fetching ... first name = " + firstName;     // ?firstName=%20SHRAYANSH  -> shrayansh
    }
}
```

### 5. `@PathVariable`

```java title="SampleController.java (path variable)" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class SampleController {

    @GetMapping(path = "/fetchUser/{firstName}")          // the placeholder is part of the mapping
    public String getUserDetails(@PathVariable(value = "firstName") String firstName) {
        return "fetching and returning user details based on first name = " + firstName;
    }
}
// GET /api/fetchUser/Prabhu -> "fetching and returning user details based on first name = Prabhu"
```

### 6. `@RequestBody` with a JSON property mapping

```java title="User.java" showLineNumbers
public class User {

    // highlight-next-line
    @JsonProperty("user_name")       // JSON key user_name <-> Java field username
    String username;
    String email;

    public String getUsername() { return username; }
    public void setUsername(String username) { this.username = username; }
    public String getEmail() { return email; }
    public void setEmail(String email) { this.email = email; }
}
```

```java title="SampleController.java (request body)" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class SampleController {

    @PostMapping(path = "/saveUser")
    public String getUserDetails(@RequestBody User user) {     // Jackson builds the User from the JSON
        return "User created " + user.getUsername() + ":" + user.getEmail();
    }
}
// curl -X POST http://localhost:8080/api/saveUser -H "Content-Type: application/json"
//      -d '{ "user_name": "Shrayansh", "email": "sjxyztest@gmail.com" }'
// -> User created Shrayansh:sjxyztest@gmail.com
```

### 7. `ResponseEntity` with an explicit status

```java title="SampleController.java (ResponseEntity)" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class SampleController {

    @GetMapping(path = "/fetchUser")
    public ResponseEntity<String> getUserDetails(@RequestParam(value = "firstName") String firstName) {
        String output = "Fetched User details of " + firstName;
        // highlight-next-line
        return ResponseEntity.status(HttpStatus.OK).body(output);   // status + (headers) + body
    }
}
// GET /api/fetchUser?firstName=Prabhu -> 200 OK, body: Fetched User details of Prabhu
```

### 8. Making the status depend on the outcome

```java title="Status decided at run time" showLineNumbers
@PostMapping("/users")
public ResponseEntity<User> create(@RequestBody User user) {
    User saved = service.save(user);
    URI location = URI.create("/api/users/" + saved.getId());
    return ResponseEntity.created(location).body(saved);        // 201 Created + Location header
}

@GetMapping("/users/{id}")
public ResponseEntity<User> find(@PathVariable Long id) {
    return service.find(id)
            .map(ResponseEntity::ok)                            // 200 with the body
            .orElse(ResponseEntity.notFound().build());         // 404 with no body
}
```

## 🧪 Predict the Output

<Predict n="1" title="Class path plus method path" output="/api/fetchUser">

```java
@RestController
@RequestMapping("/api/")
class SampleController {
    @GetMapping("/fetchUser")
    String get() { return "ok"; }
}
// Which URL path answers?
```

The class-level path is the common prefix and the method-level path the specific part. Spring joins them and normalises the doubled slash, so the endpoint is `/api/fetchUser` (run in the mini dispatcher: `joined path : /api/fetchUser`).

</Predict>

<Predict n="2" title="A required parameter is missing" output="400 Bad Request: missing 'firstName'">

```java
// handler: @RequestParam(name = "firstName") String firstName   (required defaults to true)
// request:  GET /api/fetchUser?lastName=JAIN&age=32
```

Parameters are required by default. With `firstName` absent the controller method is never invoked and the client gets 400. In Spring the exception behind it is `MissingServletRequestParameterException`.

</Predict>

<Predict n="3" title="An optional parameter that is absent" output="200 first=SHRAYANSH, last=null, age=32">

```java
// handler: @RequestParam(name = "lastName", required = false) String lastName
// request:  GET /api/fetchUser?firstName=SHRAYANSH&age=32
```

With `required = false` the method runs and `lastName` is `null`, which the concatenated string prints as the text `null`. Add a `defaultValue` if you would rather get a real fallback than a null.

</Predict>

<Predict n="4" title="A number that is not a number" output="400 Bad Request: type mismatch for 'age'">

```java
// handler: @RequestParam(name = "age") int age
// request:  GET /api/fetchUser?firstName=SHRAYANSH&age=abc
```

Spring tries to convert the string `abc` to `int`, fails and answers 400 (a `MethodArgumentTypeMismatchException`) without calling your method. Conversion errors never reach the controller body.

</Predict>

<Predict n="5" title="The PropertyEditor from the notes" output="[shrayansh]">

```java
FirstNamePropertyEditor ed = new FirstNamePropertyEditor();   // setAsText: setValue(text.trim().toLowerCase())
ed.setAsText("  SHRAYANSH ");
System.out.println("[" + ed.getValue() + "]");
```

`setAsText` trims the spaces and lower-cases the text, then stores it with `setValue`. The brackets in the print show that no whitespace is left. Registered with `@InitBinder`, Spring would hand your method this cleaned value for `firstName`.

</Predict>

<Predict n="6" title="@Controller without @ResponseBody" output="the returned String is treated as a view name, so the text is not sent as the body">

```java
@Controller
class HelloController {
    @GetMapping("/hello")
    String hello() { return "Hello from concept and coding"; }
}
```

In a plain `@Controller` the returned `String` is a **view name**. Spring tries to resolve a template with that name and, finding none, produces an error page (404 or a view-resolution error) instead of the text. Adding `@ResponseBody`, or switching to `@RestController`, makes the string the response body.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From @RestController to ResponseEntity">
<Rung q="What is the difference between @Controller and @RestController?">

`@RestController` is `@Controller` plus `@ResponseBody`. In a plain controller the returned string is a view name; in a REST controller the return value is written to the HTTP response body (objects as JSON).

</Rung>
<Rung q="How does @RequestMapping work at class level and method level, and what are its attributes?">

Class level gives the common prefix, method level the specific path; Spring concatenates them. Attributes: `value`/`path` (aliases), `method`, `consumes`, `produces`, `params`, `headers`. `@GetMapping` and friends preset the HTTP method.

</Rung>
<Rung q="@RequestParam versus @PathVariable, and what happens when the input is missing or invalid?">

`@PathVariable` takes part of the path to identify a resource; `@RequestParam` takes query-string values for filtering. A missing required parameter or a failed conversion gives 400 and the method is not invoked; `required = false` yields null, `defaultValue` a fallback, and a primitive optional parameter causes a 500.

</Rung>
<Rung q="How does @RequestBody work, and which status codes can go wrong?">

An `HttpMessageConverter` chosen from the Content-Type (Jackson for JSON) deserialises the body into the parameter. No or wrong Content-Type gives 415, malformed JSON gives 400. A `produces` mismatch on the response side gives 406, and a wrong HTTP method gives 405.

</Rung>
<Rung q="How would you customise String conversion for all controllers instead of one?">

A `PropertyEditor` registered in `@InitBinder` applies to that controller and is not thread-safe, so one instance per binder. For the whole application register a stateless `Converter` or `Formatter` through `WebMvcConfigurer.addFormatters`; Spring applies it automatically wherever the target type is needed.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[POST succeeds but every saved field is null]
**Symptom:** the `/saveUser` call returns 200, yet the stored record has `username = null` while `email` is fine.
**Why:** the client sends `{"username": "Prabhu"}` but the model maps the field with `@JsonProperty("user_name")`, so the key `username` matches nothing. Jackson ignores unknown keys by default and leaves the field null instead of failing.
**Fix:** align the JSON key and the mapping (or share a documented contract), and add `@Valid` with `@NotBlank` so a missing value becomes a clear 400.
**Prevention:** contract tests on the DTOs, and consider `spring.jackson.deserialization.fail-on-unknown-properties=true` for strict APIs.
:::

:::incident[Optional age parameter causes sporadic 500s]
**Symptom:** `GET /api/fetchUser?firstName=A` returns 500 for clients that omit `age`, while clients that send it work.
**Why:** the handler declares `@RequestParam(required = false) int age`. When `age` is absent Spring cannot pass `null` to a primitive and throws an `IllegalStateException`, which surfaces as 500 instead of 400.
**Fix:** declare `Integer age` (and handle null) or use `defaultValue = "0"`.
**Prevention:** never use primitives for optional parameters, and add a controller test for the missing-parameter case.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"What is the difference between @Controller and @RestController, and between @RequestParam and @PathVariable?"** `@RestController` = `@Controller` + `@ResponseBody` (return values go into the body). `@PathVariable` identifies a resource from the URL path (`/users/42`); `@RequestParam` filters or modifies with the query string (`?role=admin`).
:::

- **Required by default.** `@RequestParam` is required unless `required = false` or `defaultValue` is set; absence gives 400.
- **Primitive plus optional = 500.** Use wrappers or defaults for optional numbers.
- **Content-Type matters.** `@RequestBody` needs `Content-Type: application/json` (415 otherwise); `consumes` and `produces` mismatches give 415 and 406.
- **405 versus 404.** Right path with the wrong HTTP method is 405, an unknown path is 404.
- **One body only.** A method can have a single `@RequestBody`.
- **Unknown JSON keys are ignored.** Silent nulls come from mismatched names unless you enable strict deserialisation.
- **Parameter names.** Without an explicit `name`, binding relies on the `-parameters` compiler flag (set by the Boot parent POM).
- **`PropertyEditor` is stateful.** Not thread-safe; prefer `Converter` / `Formatter` for application-wide conversion.
- **`@Controller` returns view names.** Forgetting `@ResponseBody` turns your text into a missing-view error.
- **`ResponseEntity` beats `@ResponseStatus`** when the status or headers vary per request.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Class and response annotations**
- 🔴 `@Controller` handles HTTP requests and is a `@Component`; `@RestController` = `@Controller` + `@ResponseBody`.
- 🔴 `@ResponseBody` writes the return value into the response body; without it a plain `@Controller` string is a view name.

**Mapping**
- 🔴 `@RequestMapping` maps requests to a class (common prefix) or a method (specific path); the paths are concatenated.
- 🔴 Attributes: `value`/`path` (same), `method`, `consumes`, `produces`, plus `params`, `headers`.
- 🟠 `@GetMapping`, `@PostMapping`, `@PutMapping`, `@DeleteMapping`, `@PatchMapping` are shortcuts.
- 🟠 Errors: no path = 404, wrong method = 405, consumes mismatch = 415, produces mismatch = 406.

**Binding**
- 🔴 `@RequestParam`: query parameters; required by default (400 when missing), `required = false` gives null, `defaultValue` gives a fallback.
- 🔴 Automatic type conversion: primitives, wrappers, String, enums, custom types (via editor or converter); failure gives 400.
- 🔴 `@PathVariable`: values from the path via `/x/{name}`; identifies a resource.
- 🔴 `@RequestBody`: JSON body to object via `HttpMessageConverter` (Jackson); `@JsonProperty` maps names; needs Content-Type.
- 🔴 `ResponseEntity`: whole response (status, headers, body) decided at run time.
- 🟠 `@InitBinder` + `PropertyEditor` customise conversion per controller; `Converter` / `Formatter` are the stateless, global option.
- 🟡 Internals: `RequestMappingHandlerMapping` builds the routing table, argument resolvers bind parameters, `@AliasFor` powers composed annotations.

:::speak[Walk me through how a request reaches a Spring Boot controller method]
The request reaches DispatcherServlet, which asks the handler mapping for a match. At startup Spring scanned my beans for @RequestMapping and its shortcuts like @GetMapping, so it can look up the method by path, HTTP method and content types. My class is a @RestController, which is @Controller plus @ResponseBody, so whatever the method returns is written to the response body, JSON for objects. Before calling the method Spring binds its arguments: @RequestParam reads query parameters, required by default, and converts the string to the declared type; @PathVariable reads values from the path, which I use to identify a resource; and @RequestBody deserialises the JSON body through Jackson, which needs the right Content-Type. If a required parameter is missing or a number is malformed, Spring answers 400 before my code runs. For the response I return a plain object for a simple 200, or a ResponseEntity when the status or headers depend on the outcome, such as 201 with a Location header or a 404.
:::

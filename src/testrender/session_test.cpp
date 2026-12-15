// Copyright Contributors to the Open Shading Language project.
// SPDX-License-Identifier: BSD-3-Clause
// https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

// Smoke test for the reusable TestRenderSession API.

#include <OSL/testrender.h>

#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imagebuf.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#ifndef TESTRENDER_STDOSL_PATH
#    error "TESTRENDER_STDOSL_PATH must be defined by the build"
#endif


namespace {

int
fail(const char* what, const std::string& error)
{
    std::fprintf(stderr, "%s: %s\n", what, error.c_str());
    return 1;
}



// Prepare a session whose camera only sees a quad with the given material.
// The material's output is always named "result".
bool
prepare_quad(OSL::TestRenderSession& session, const std::string& material,
             const std::string& envmap, std::string& error)
{
    OSL::TestRenderSettings settings;
    settings.stdoslPath = TESTRENDER_STDOSL_PATH;
    OSL::TestRenderMesh mesh;
    mesh.positions = { -4, -4, 0, 4, -4, 0, 4, 4, 0, -4, 4, 0 };
    mesh.triangles = { 0, 1, 2, 0, 2, 3 };
    OSL::TestRenderCamera camera;
    camera.width  = 16;
    camera.height = 16;
    return session.initialize(settings, error) && session.setScene(mesh, error)
           && session.setCamera(camera, error)
           && session.setMaterialFromOsl(material, "quad", "result", error)
           && session.setEnvironmentMap(envmap, error)
           && session.prepare(error);
}



// Render and return the average color.  Fails if any pixel is not finite.
bool
render_average(OSL::TestRenderSession& session, int samples, float (&avg)[3],
               std::string& error)
{
    std::vector<float> rgb;
    int width = 0, height = 0;
    if (!session.renderSamples(samples, error))
        return false;
    if (!session.copyFrame(rgb, width, height)) {
        error = "no frame";
        return false;
    }
    avg[0] = avg[1] = avg[2] = 0.0f;
    for (size_t i = 0; i < rgb.size(); ++i) {
        if (!std::isfinite(rgb[i])) {
            error = "frame contains non-finite pixels";
            return false;
        }
        avg[i % 3] += rgb[i] / float(width * height);
    }
    return true;
}



bool
is_color(const float (&c)[3], float r, float g, float b)
{
    return std::abs(c[0] - r) < 1e-3f && std::abs(c[1] - g) < 1e-3f
           && std::abs(c[2] - b) < 1e-3f;
}



const char* red_material     = "shader quad(output closure color result = 0)\n"
                               "{ result = color(1, 0, 0) * emission(); }\n";
const char* green_material   = "shader quad(output closure color result = 0)\n"
                               "{ result = color(0, 1, 0) * emission(); }\n";
const char* diffuse_material = "shader quad(output closure color result = 0)\n"
                               "{ result = 0.8 * diffuse(N); }\n";



// Editing a material without renaming its shader must change the image, and a
// rejected edit must leave the previous material rendering without errors.
int
test_material_updates()
{
    std::string error;
    float avg[3];
    OSL::TestRenderSession session;
    if (!prepare_quad(session, red_material, "", error)
        || !render_average(session, 1, avg, error))
        return fail("material update setup", error);
    if (!is_color(avg, 1, 0, 0))
        return fail("material update", "initial material is not red");

    if (!session.setMaterialFromOsl(green_material, "quad", "result", error)
        || !render_average(session, 1, avg, error))
        return fail("material update", error);
    if (!is_color(avg, 0, 1, 0))
        return fail("material update", "edited material was not used");

    if (session.setMaterialFromOsl(red_material, "quad", "missing", error))
        return fail("material update", "unknown output should be rejected");
    if (error.empty())
        return fail("material update", "rejected without an error message");
    error.clear();
    if (!render_average(session, 1, avg, error))
        return fail("render after a rejected material", error);
    if (!is_color(avg, 0, 1, 0))
        return fail("material update", "rejected material was used");
    return 0;
}



// Environments that are partly or entirely black must not produce NaNs.
int
test_dark_environments()
{
    const std::string envmap = "testrender_session_half_black.exr";
    OIIO::ImageBuf image(OIIO::ImageSpec(64, 32, 3, OIIO::TypeFloat));
    for (OIIO::ImageBuf::Iterator<float> p(image); !p.done(); ++p)
        for (int c = 0; c < 3; ++c)
            p[c] = p.x() < 32 ? 1.0f : 0.0f;
    if (!image.write(envmap))
        return fail("write environment map", image.geterror());

    std::string error;
    float avg[3];
    int result = 0;
    {
        OSL::TestRenderSession session;
        if (!prepare_quad(session, diffuse_material, envmap, error)
            || !render_average(session, 16, avg, error))
            result = fail("half black environment", error);
        else if (!(avg[0] > 0.0f && avg[0] < 0.8f))
            result = fail("half black environment", "unexpected brightness");

        // Zero intensity turns the light off altogether.
        if (!session.setLightIntensity(0.0f, error)
            || !render_average(session, 4, avg, error))
            result = fail("zero light intensity", error);
        else if (!is_color(avg, 0, 0, 0))
            result = fail("zero light intensity", "image is not black");
    }
    OIIO::Filesystem::remove(envmap);
    return result;
}



// An environment map that cannot be read must be rejected every time it is
// set, and must leave the previous environment rendering without errors.
int
test_unreadable_environments()
{
    const std::string garbage   = "testrender_session_garbage.exr";
    const std::string truncated = "testrender_session_truncated.exr";
    std::ofstream(garbage) << "not an image";

    // The header of this one is intact, but most of its pixels are missing.
    OIIO::ImageBuf image(OIIO::ImageSpec(256, 128, 3, OIIO::TypeFloat));
    for (OIIO::ImageBuf::Iterator<float> p(image); !p.done(); ++p)
        for (int c = 0; c < 3; ++c)
            p[c] = float((p.x() * 7919 + p.y() * 104729 + c) % 1000);
    std::string bytes;
    if (!image.write(truncated)
        || !OIIO::Filesystem::read_text_file(truncated, bytes))
        return fail("write environment map", image.geterror());
    std::ofstream(truncated, std::ios::binary)
        .write(bytes.data(), std::streamsize(bytes.size() / 4));

    std::string error;
    float before[3], after[3];
    int result = 0;
    OSL::TestRenderSession session;
    if (!prepare_quad(session, diffuse_material, "", error)
        || !render_average(session, 1, before, error))
        result = fail("unreadable environment setup", error);
    for (const std::string& envmap :
         { garbage, garbage, truncated, truncated }) {
        error.clear();
        if (session.setEnvironmentMap(envmap, error))
            result = fail("unreadable environment was accepted", envmap);
        else if (error.empty())
            result = fail("rejected without an error message", envmap);
        if (session.samplesDone() != 1)
            result = fail("rejected environment reset the frame", envmap);
    }
    if (!session.setLightIntensity(0.5f, error)
        || !session.setLightIntensity(1.0f, error)
        || !render_average(session, 1, after, error))
        result = fail("render after a rejected environment", error);
    else if (!is_color(after, before[0], before[1], before[2]))
        result = fail("rejected environment", "image has changed");

    // Before prepare(), missing pixels are reported by prepare() instead.
    OSL::TestRenderSession unprepared;
    if (prepare_quad(unprepared, diffuse_material, truncated, error)
        || unprepared.prepare(error))
        result = fail("prepare", "truncated environment was accepted");
    if (!unprepared.setEnvironmentMap("", error) || !unprepared.prepare(error)
        || !render_average(unprepared, 1, after, error))
        result = fail("prepare after removing the environment", error);

    OIIO::Filesystem::remove(garbage);
    OIIO::Filesystem::remove(truncated);
    return result;
}



// A cancel() that arrives before renderSamples() starts must not be lost, and
// must only affect one call.
int
test_cancel_before_render()
{
    std::string error;
    OSL::TestRenderSession session;
    if (!prepare_quad(session, red_material, "", error))
        return fail("cancel setup", error);
    session.cancel();
    if (!session.renderSamples(4, error))
        return fail("cancelled renderSamples", error);
    if (session.samplesDone() != 0)
        return fail("cancel", "request made before rendering was lost");
    if (!session.renderSamples(2, error))
        return fail("renderSamples after cancel", error);
    if (session.samplesDone() != 2)
        return fail("cancel", "request affected more than one call");
    return 0;
}



// The "normal" pass must show the normals supplied with the mesh.
int
test_normal_pass()
{
    std::string error;
    float avg[3];
    OSL::TestRenderSession session;
    OSL::TestRenderSettings settings;
    settings.stdoslPath = TESTRENDER_STDOSL_PATH;
    OSL::TestRenderMesh mesh;
    mesh.positions     = { -4, -4, 0, 4, -4, 0, 4, 4, 0, -4, 4, 0 };
    mesh.triangles     = { 0, 1, 2, 0, 2, 3 };
    mesh.normals       = { 0.6f, 0.0f, 0.8f };
    mesh.normalIndices = { 0, 0, 0, 0, 0, 0 };
    OSL::TestRenderCamera camera;
    camera.width  = 16;
    camera.height = 16;
    if (!session.initialize(settings, error) || !session.setScene(mesh, error)
        || !session.setCamera(camera, error)
        || !session.setMaterialFromOsl(red_material, "quad", "result", error)
        || !session.setRenderPass("normal", error) || !session.prepare(error)
        || !render_average(session, 1, avg, error))
        return fail("normal pass", error);
    if (!is_color(avg, 0.8f, 0.5f, 0.9f))
        return fail("normal pass", "mesh normals were not used");
    return 0;
}



// Changing the scene must keep the previous frame available until the next
// pass completes, rather than publishing an empty one.
int
test_frame_kept_after_changes()
{
    std::string error;
    std::vector<float> rgb, kept;
    int width = 0, height = 0;
    OSL::TestRenderSession session;
    if (!prepare_quad(session, red_material, "", error))
        return fail("frame setup", error);
    if (session.copyFrame(rgb, width, height))
        return fail("copyFrame", "there is a frame before the first pass");
    if (!session.renderSamples(1, error)
        || !session.copyFrame(rgb, width, height))
        return fail("first frame", error);

    OSL::TestRenderCamera camera;
    camera.width  = 24;
    camera.height = 20;
    if (!session.setCamera(camera, error)
        || !session.setMaterialFromOsl(green_material, "quad", "result", error)
        || !session.setLightIntensity(0.5f, error))
        return fail("scene changes", error);
    if (!session.copyFrame(kept, width, height) || kept != rgb || width != 16
        || height != 16 || session.samplesDone() != 0)
        return fail("scene changes", "previous frame was not kept");

    float avg[3];
    if (!render_average(session, 1, avg, error))
        return fail("frame after changes", error);
    if (!session.copyFrame(rgb, width, height) || width != 24 || height != 20
        || !is_color(avg, 0, 1, 0))
        return fail("frame after changes", "new frame was not published");
    return 0;
}



// Cancelling in the middle of a pass must not publish the unfinished pass, and
// resuming must give the same image as rendering without interruption.
int
test_cancel_during_render()
{
    const int samples = 4;
    std::string error;
    std::vector<float> expected, rgb;
    int width = 0, height = 0;
    OSL::TestRenderCamera camera;
    camera.width  = 256;
    camera.height = 256;

    OSL::TestRenderSession reference, session;
    if (!prepare_quad(reference, diffuse_material, "", error)
        || !reference.setCamera(camera, error)
        || !reference.renderSamples(samples, error)
        || !reference.copyFrame(expected, width, height)
        || !prepare_quad(session, diffuse_material, "", error)
        || !session.setCamera(camera, error))
        return fail("cancel during render setup", error);

    for (int attempt = 0; session.samplesDone() < samples; ++attempt) {
        // Stop interrupting eventually, so that this always finishes.
        std::thread canceller;
        if (attempt < 20)
            canceller = std::thread([&session, attempt] {
                std::this_thread::sleep_for(
                    std::chrono::microseconds(500 * attempt));
                session.cancel();
            });
        const bool ok = session.renderSamples(samples - session.samplesDone(),
                                              error);
        if (canceller.joinable())
            canceller.join();
        if (!ok)
            return fail("cancel during render", error);
        if (session.copyFrame(rgb, width, height)
            != (session.samplesDone() > 0))
            return fail("cancel during render", "unfinished pass published");
    }
    if (rgb != expected)
        return fail("cancel during render", "resumed image differs");
    return 0;
}



// Shaders must see the field of view of the current camera.
int
test_camera_attributes()
{
    const char* material = "shader quad(output closure color result = 0)\n"
                           "{\n"
                           "    float fov = 0;\n"
                           "    getattribute(\"camera:fov\", fov);\n"
                           "    result = color(fov / 100) * emission();\n"
                           "}\n";
    std::string error;
    float avg[3];
    OSL::TestRenderSession session;
    if (!prepare_quad(session, material, "", error)
        || !render_average(session, 1, avg, error))
        return fail("camera attributes", error);
    if (!is_color(avg, 0.45f, 0.45f, 0.45f))
        return fail("camera attributes", "wrong default camera:fov");

    OSL::TestRenderCamera camera;
    camera.fov    = 30.0f;
    camera.width  = 32;
    camera.height = 16;
    if (!session.setCamera(camera, error)
        || !render_average(session, 1, avg, error))
        return fail("camera attributes", error);
    if (!is_color(avg, 0.3f, 0.3f, 0.3f))
        return fail("camera attributes", "camera:fov was not updated");
    return 0;
}

}  // namespace


int
main()
{
    if (int result = test_material_updates() | test_dark_environments()
                     | test_unreadable_environments()
                     | test_cancel_before_render() | test_normal_pass()
                     | test_frame_kept_after_changes()
                     | test_cancel_during_render() | test_camera_attributes())
        return result;

    std::string error;

    // Methods that require an initialized session must fail safely.
    OSL::TestRenderSession uninitialized;
    if (uninitialized.setRenderPass("combined", error))
        return fail("setRenderPass before initialize should fail", error);

    OSL::TestRenderSession session;
    OSL::TestRenderSettings settings;
    settings.stdoslPath = TESTRENDER_STDOSL_PATH;
    if (!session.initialize(settings, error))
        return fail("initialize", error);

    OSL::TestRenderMesh mesh;
    mesh.positions = { -1, -1, 0, 1, -1, 0, 0, 1, 0 };
    mesh.normals   = { 0, 0, 1, 0, 0, 1, 0, 0, 1 };
    mesh.texcoords = { 0, 0, 1, 0, 0.5f, 1 };

    // Out-of-range indices must be rejected without disturbing the session.
    mesh.triangles = { 0, 1, 3 };
    if (session.setScene(mesh, error))
        return fail("setScene with an out-of-range index should fail", error);

    mesh.triangles = { 0, 1, 2 };

    // Malformed optional arrays must be rejected instead of silently ignored.
    mesh.normals.push_back(0.0f);
    if (session.setScene(mesh, error))
        return fail("setScene with malformed normals should fail", error);
    mesh.normals.pop_back();

    mesh.normalIndices = { 0, 1 };
    if (session.setScene(mesh, error))
        return fail("setScene with malformed normal indices should fail",
                    error);
    mesh.normalIndices.clear();

    mesh.texcoords.push_back(0.0f);
    if (session.setScene(mesh, error))
        return fail("setScene with malformed texture coordinates should fail",
                    error);
    mesh.texcoords.pop_back();

    if (!session.setScene(mesh, error))
        return fail("setScene", error);

    OSL::TestRenderCamera camera;
    camera.width  = 32;
    camera.height = 32;
    if (!session.setCamera(camera, error))
        return fail("setCamera", error);

    static const char* shader = "shader session_test(color Cin = color(0.8))\n"
                                "{\n"
                                "    Ci = Cin * diffuse(N);\n"
                                "}\n";
    if (!session.setMaterialFromOsl(shader, "session_test", "Ci", error))
        return fail("setMaterialFromOsl", error);

    // A missing environment map must be reported, not silently ignored.
    if (session.setEnvironmentMap("testrender-does-not-exist.exr", error))
        return fail("setEnvironmentMap with a missing file should fail", error);

    if (!session.setLightIntensity(0.5f, error))
        return fail("setLightIntensity", error);
    if (!session.setRenderPass("normal", error))
        return fail("setRenderPass", error);

    if (!session.prepare(error))
        return fail("prepare", error);
    if (!session.renderSamples(1, error))
        return fail("renderSamples", error);

    std::vector<float> rgb;
    int width = 0, height = 0;
    if (!session.copyFrame(rgb, width, height))
        return fail("copyFrame", "no frame");
    if (width != camera.width || height != camera.height
        || rgb.size() != size_t(width) * size_t(height) * 3
        || session.samplesDone() != 1) {
        std::fprintf(stderr,
                     "unexpected frame %dx%d (%zu values), samples=%d\n", width,
                     height, rgb.size(), session.samplesDone());
        return 1;
    }

    // Updating the background after prepare must reset accumulation, and
    // progressive passes must keep adding samples.
    if (!session.setLightIntensity(0.75f, error))
        return fail("setLightIntensity after prepare", error);
    if (!session.renderSamples(1, error))
        return fail("renderSamples after light update", error);
    if (!session.renderSamples(1, error))
        return fail("second progressive renderSamples", error);
    if (session.samplesDone() != 2) {
        std::fprintf(stderr, "expected 2 progressive samples, got %d\n",
                     session.samplesDone());
        return 1;
    }

    if (!session.setRenderPass("combined", error))
        return fail("setRenderPass after prepare", error);
    if (!session.renderSamples(1, error))
        return fail("renderSamples after pass update", error);
    if (session.samplesDone() != 1) {
        std::fprintf(stderr,
                     "expected accumulation reset after pass update, "
                     "got %d samples\n",
                     session.samplesDone());
        return 1;
    }

    return 0;
}

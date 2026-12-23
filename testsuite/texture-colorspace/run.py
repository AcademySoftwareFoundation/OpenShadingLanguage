#!/usr/bin/env python

# Copyright Contributors to the Open Shading Language project.
# SPDX-License-Identifier: BSD-3-Clause
# https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

command += oiiotool ("-pattern constant:color=0.5,0.5,0.5 64x64 3 -d half -otex grey.exr")
command += oiiotool ("-pattern constant:color=1,0,0 64x64 3 -d half -otex red.exr")

# OIIO and OSL initialize their working color spaces seperately (also with different 
# string ids). OSL also defaults to sRGB.
command += testshade("                    --texoptions colorspace=lin_rec709 --param working Rec709 -g 1 1 --center -od half -o Cout out.exr test")
command += testshade("--colorspace ACEScg --texoptions colorspace=lin_ap1    --param working ACEScg -g 1 1 --center -od half -o Cout out.exr test")
outputs = [ "out.txt" ]

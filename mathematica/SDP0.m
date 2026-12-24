(* ::Package:: *)

BeginPackage["SDP0`"]
SDP0Solve::usage = "SDP0Solve[objective, variables, blocks] maximizes an integer affine objective subject to positive semidefinite matrix blocks and verifies the result."
Begin["`Private`"]

rootDir = DirectoryName[$InputFileName, 2];
defaultBin[backend_] := Module[{folders},
  folders = If[backend == "cuda", {"build-gpu", "build-cuda"}, {"build", "build-gpu"}];
  SelectFirst[FileNameJoin[{rootDir, #}] & /@ folders,
    FileExistsQ[FileNameJoin[{#, "sdp0"}]] &, FileNameJoin[{rootDir, First[folders]}]]
];
Options[SDP0Solve] = {"BinaryDirectory" -> Automatic, "Backend" -> "crt",
  "PrecisionBits" -> 512, "Threads" -> 1, "Directory" -> Automatic};

SDP0Solve[obj_, vars_List, blocks_List, OptionsPattern[]] := Module[
  {bin = OptionValue["BinaryDirectory"], dir = OptionValue["Directory"],
   bits = OptionValue["PrecisionBits"], threads = OptionValue["Threads"],
   backend = Replace[OptionValue["Backend"], "gpu" -> "cuda"], fail, coeff, block, data, path, run,
   output, field, reason, certificate, tag},
  fail[msg_] := Throw[Failure["SDP0", <|"MessageTemplate" -> msg|>], tag];
  Catch[
    If[vars === {} || !VectorQ[vars, Head[#] === Symbol &] || !DuplicateFreeQ[vars],
      fail["Use a nonempty list of distinct, unassigned variables."]];
    If[blocks === {}, fail["Supply at least one matrix."]];
    If[!IntegerQ[bits] || bits <= 0 || !IntegerQ[threads] || threads <= 0 ||
       !MemberQ[{"crt", "cuda", "ref"}, backend], fail["Invalid solver options."]];

    (* Match the Python interface. The first coordinate is fixed to one. *)
    coeff[expr_] := Module[{p = Expand[expr], c},
      If[!PolynomialQ[p, vars], fail["Expected an affine polynomial."]];
      c = Prepend[Coefficient[p, #] & /@ vars, p /. Thread[vars -> 0]];
      If[!VectorQ[c, IntegerQ] || Expand[p - c . Prepend[vars, 1]] =!= 0,
        fail["Use affine expressions with integer coefficients."]];
      ToString /@ c
    ];
    block[m_] := Module[{entries},
      If[!MatrixQ[m] || Length[m] == 0 || Length[m] != Length[First[m]],
        fail["Each block must be a nonempty square matrix."]];
      entries = Map[List /@ coeff[#] &, m, {2}];
      If[entries =!= Transpose[entries], fail["Each matrix must be symmetric."]];
      <|"polynomials" -> entries|>
    ];
    data = <|"objective" -> coeff[obj], "normalization" -> coeff[1],
      "PositiveMatrixWithPrefactorArray" -> (block /@ blocks)|>;

    bin = If[bin === Automatic, defaultBin[backend], ExpandFileName[bin]];
    If[!AllTrue[{"sdp0", "sdp0-verify"}, FileExistsQ[FileNameJoin[{bin, #}]] &],
      fail["Build both executables or set BinaryDirectory to their folder."]];
    If[dir =!= Automatic && FileExistsQ[dir], fail["Choose a new output directory."]];
    dir = If[dir === Automatic, CreateDirectory[], CreateDirectory[ExpandFileName[dir]]];
    If[!StringQ[dir], fail["Cannot create output directory."]];
    path[name_] := FileNameJoin[{dir, name}];
    If[Export[path["input.json"], data, "RawJSON"] === $Failed, fail["Cannot write input."]];
    run[name_, args_] := Module[{r},
      r = RunProcess[Prepend[args, FileNameJoin[{bin, name}]]];
      If[!AssociationQ[r], fail["Could not run " <> name]];
      Export[path[name <> ".log"], r["StandardOutput"] <> r["StandardError"], "Text"];
      If[r["ExitCode"] =!= 0, fail[name <> " failed. See " <> path[name <> ".log"]]]
    ];
    run["sdp0", {"-i", path["input.json"], "-o", dir, "--noCompress",
      "--backend", backend, "--precision", ToString[bits], "--threads", ToString[threads],
      "--writeSolution", "y,X"}];
    output = Import[path["out.txt"], "Lines"];
    field[k_] := Module[{lines = Select[output, StringStartsQ[#, k <> " "] &]},
      If[Length[lines] != 1, fail["Missing or ambiguous solver field " <> k]];
      StringTrim[Last[StringSplit[First[lines], "="]], (WhitespaceCharacter | ";" | "\"")..]
    ];
    reason = field["terminateReason"];
    If[reason =!= "found primal-dual optimal solution", fail[reason]];
    run["sdp0-verify", {"--pmp", path["input.json"], "--out", path["out.txt"],
      "--y", path["y.txt"], "--X", path["X.txt"], "--prec", ToString[bits],
      "--tol", "0", "--require-bracket", "--status-json", path["certificate.json"]}];
    certificate = Import[path["certificate.json"], "RawJSON"];
    If[!TrueQ[certificate["bracket"]["rigorous"]], fail["No rigorous bracket."]];
    <|"Objective" -> field["dualObjective"], "Bracket" -> certificate["bracket"],
      "Directory" -> dir|>,
    tag]
]
End[]
EndPackage[]

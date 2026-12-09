-- ADR 0013 witness fixture C (EDOPro-comparable reader): the same public condition as
-- c92010010, without EFFECT_REVEAL_ONFIELD (which EDOPro does not define). Used only for the
-- matched-script reference arm; the MyCard-only writer is absent there by construction.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	e:SetCondition(s.cond)
	c:RegisterEffect(e)
end
function s.cond(e)
	return PW_REVEALED ~= nil
end
